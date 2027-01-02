// SPDX-License-Identifier: AGPL-3.0-only

use std::{
    collections::VecDeque,
    io::Write as _,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, AtomicUsize, Ordering},
        mpsc,
    },
};

use crate::{
    chess::chessmove::Move,
    search::{LMTable, parameters::Config},
    timemgmt::{SearchLimit, TimeManager},
    util::{BatchedAtomicCounter, MAX_DEPTH},
};

#[cfg(feature = "stats")]
use crate::chess::board::movegen::MAX_POSITION_MOVES;

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
#[repr(align(64))] // these get stuck in a vec and each thread accesses its own index
pub struct SearchInfo<'a> {
    /// The number of nodes searched.
    pub nodes: BatchedAtomicCounter<'a>,
    /// The number of tablebase hits.
    pub tbhits: BatchedAtomicCounter<'a>,
    /// A table storing the number of nodes under the root move(s).
    pub root_move_nodes: [[u64; 64]; 64], // [from][to]
    /// Signal to stop the search.
    pub stopped: &'a AtomicBool,
    /// Shared runtime controls and UCI-settable options.
    pub control: &'a Control,
    /// The highest depth reached (selective depth).
    pub seldepth: i32,
    /// A handle to a buffered stdin command queue.
    pub stdin_rx: Option<&'a Mutex<StdinQueue>>,
    /// Whether to print the search info to stdout.
    pub print_to_stdout: bool,
    /// Search parameters.
    pub conf: Config,
    /// LMR + LMP lookup table.
    pub lm_table: LMTable,
    /// The time manager.
    pub clock: TimeManager,

    /* Conditionally-compiled stat trackers: */
    /// The number of fail-highs found (beta cutoffs).
    #[cfg(feature = "stats")]
    pub failhigh: u64,
    /// The number of fail-highs that occurred on a given ply.
    #[cfg(feature = "stats")]
    pub failhigh_index: [u64; MAX_POSITION_MOVES],
    /// Tracks fail-highs of different types.
    #[cfg(feature = "stats")]
    pub failhigh_types: [u64; 8],
    /// The number of fail-highs found in quiescence search.
    #[cfg(feature = "stats")]
    pub qfailhigh: u64,
    /// The number of fail-highs that occurred on a given ply in quiescence search.
    #[cfg(feature = "stats")]
    pub qfailhigh_index: [u64; MAX_POSITION_MOVES],
}

/// Buffered stdin command queue shared between the UCI main loop and in-search checkups.
#[derive(Debug)]
pub struct StdinQueue {
    pending: VecDeque<String>,
    rx: mpsc::Receiver<String>,
}

impl StdinQueue {
    /// Create a new queue backed by `rx`.
    pub const fn new(rx: mpsc::Receiver<String>) -> Self {
        Self {
            pending: VecDeque::new(),
            rx,
        }
    }

    /// Blocking receive for the main UCI loop, draining queued commands first in FIFO order.
    pub fn recv(&mut self) -> Result<String, mpsc::RecvError> {
        if let Some(cmd) = self.pending.pop_front() {
            return Ok(cmd);
        }
        self.rx.recv()
    }

    /// Non-blocking pop from the front of the logical command stream (`pending` ++ `rx`).
    pub fn try_pop_front(&mut self) -> Option<String> {
        self.pending
            .pop_front()
            .or_else(|| self.rx.try_recv().ok())
    }

    /// Re-queue an unconsumed command back at the front of `pending` to preserve FIFO order.
    pub fn push_front(&mut self, cmd: String) {
        self.pending.push_front(cmd);
    }
}

#[derive(Debug)]
pub struct Control {
    pub quit: AtomicBool,
    pub go_mate_max_depth: AtomicUsize,
    pub pretty_print: AtomicBool,
    pub ponder: AtomicBool,
    pub chess960: AtomicBool,
    pub syzygy_enabled: AtomicBool,
    pub syzygy_probe_limit: AtomicU8,
    pub syzygy_probe_depth: AtomicI32,
    pub contempt: AtomicI32,
    pub search_moves: RwLock<Vec<Move>>,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            quit: AtomicBool::new(false),
            go_mate_max_depth: AtomicUsize::new(MAX_DEPTH),
            pretty_print: AtomicBool::new(true),
            ponder: AtomicBool::new(false),
            chess960: AtomicBool::new(false),
            syzygy_enabled: AtomicBool::new(false),
            syzygy_probe_limit: AtomicU8::new(7),
            syzygy_probe_depth: AtomicI32::new(1),
            contempt: AtomicI32::new(0),
            search_moves: RwLock::new(Vec::new()),
        }
    }
}

impl Control {
    pub fn set_moves(&self, moves: Vec<Move>) {
        let mut guard = self.search_moves.write().unwrap();
        *guard = moves;
    }
}

impl<'a> SearchInfo<'a> {
    pub fn new(
        stopped: &'a AtomicBool,
        nodes: &'a AtomicU64,
        tbhits: &'a AtomicU64,
        control: &'a Control,
    ) -> Self {
        let out = Self {
            nodes: BatchedAtomicCounter::new(nodes),
            tbhits: BatchedAtomicCounter::new(tbhits),
            #[allow(clippy::large_stack_arrays)]
            root_move_nodes: [[0; 64]; 64],
            stopped,
            control,
            seldepth: 0,
            stdin_rx: None,
            print_to_stdout: true,
            conf: Config::default(),
            lm_table: LMTable::new(&Config::default()),
            clock: TimeManager::default(),
            #[cfg(feature = "stats")]
            failhigh: 0,
            #[cfg(feature = "stats")]
            failhigh_index: [0; MAX_POSITION_MOVES],
            #[cfg(feature = "stats")]
            failhigh_types: [0; 8],
            #[cfg(feature = "stats")]
            qfailhigh: 0,
            #[cfg(feature = "stats")]
            qfailhigh_index: [0; MAX_POSITION_MOVES],
        };
        assert!(!out.stopped.load(Ordering::SeqCst));
        out
    }

    pub fn set_up_for_search(&mut self) {
        self.stopped.store(false, Ordering::SeqCst);
        self.nodes.reset();
        self.tbhits.reset();
        for rmnc in self.root_move_nodes.iter_mut().flatten() {
            *rmnc = 0;
        }
        self.clock.reset_for_id(&self.conf);
        #[cfg(feature = "stats")]
        {
            self.failhigh = 0;
            self.failhigh_index = [0; MAX_POSITION_MOVES];
            self.failhigh_types = [0; 8];
            self.qfailhigh = 0;
            self.qfailhigh_index = [0; MAX_POSITION_MOVES];
        }
    }

    pub fn set_stdin(&mut self, stdin_rx: &'a Mutex<StdinQueue>) {
        self.stdin_rx = Some(stdin_rx);
    }

    pub fn check_up(&self) -> bool {
        if self.stopped.load(Ordering::SeqCst) {
            return true;
        }
        if self.clock.check_up(self.stopped, self.nodes.get_global()) {
            return true;
        }
        if let Some(stdin) = self.stdin_rx
            && let Ok(mut queue) = stdin.lock()
        {
            while let Some(raw_cmd) = queue.try_pop_front() {
                let cmd = raw_cmd.trim();
                if cmd.is_empty() {
                    continue;
                }
                if cmd == "isready" {
                    println!("readyok");
                    let _ = std::io::stdout().flush();
                    continue;
                }
                // TODO: reïmplement Ponder.
                // if cmd == "ponderhit" {
                //     println!("info string limit was {:?}", self.clock.limit());
                //     let unpondering_limit = self.clock.limit().clone().from_pondering();
                //     println!("info string unpondering limit is {unpondering_limit:?}");
                //     self.clock.set_limit(unpondering_limit);
                //     self.clock.start();
                //     return self.clock.check_up(self.stopped, self.nodes.get_global());
                // }
                self.stopped.store(true, Ordering::SeqCst);
                if cmd == "quit" {
                    self.control.quit.store(true, Ordering::SeqCst);
                } else if cmd != "stop" {
                    queue.push_front(raw_cmd);
                }
                return true;
            }
        }
        false
    }

    pub fn skip_print(&self) -> bool {
        self.clock.limits.iter().any(SearchLimit::is_dynamic)
            && self.clock.elapsed().as_millis() < 50
    }

    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    #[cfg(feature = "stats")]
    pub fn log_fail_high<const QSEARCH: bool>(&mut self, move_index: usize) {
        if QSEARCH {
            self.qfailhigh += 1;
            self.qfailhigh_index[move_index] += 1;
        } else {
            self.failhigh += 1;
            self.failhigh_index[move_index] += 1;
        }
    }

    #[cfg(feature = "stats")]
    pub fn print_stats(&self) {
        #[allow(clippy::cast_precision_loss)]
        let fail_high_percentages = self
            .failhigh_index
            .iter()
            .map(|&x| (x as f64 * 100.0) / self.failhigh as f64)
            .take(10)
            .collect::<Vec<_>>();
        #[allow(clippy::cast_precision_loss)]
        let qs_fail_high_percentages = self
            .qfailhigh_index
            .iter()
            .map(|&x| (x as f64 * 100.0) / self.qfailhigh as f64)
            .take(10)
            .collect::<Vec<_>>();
        for ((i1, &x1), (i2, &x2)) in fail_high_percentages
            .iter()
            .enumerate()
            .zip(qs_fail_high_percentages.iter().enumerate())
        {
            println!("failhigh {x1:5.2}% at move {i1}     qfailhigh {x2:5.2}% at move {i2}");
        }
        #[allow(clippy::cast_precision_loss)]
        let type_percentages = self
            .failhigh_types
            .iter()
            .map(|&x| (x as f64 * 100.0) / self.failhigh as f64)
            .collect::<Vec<_>>();
        println!("failhigh ttmove        {:5.2}%", type_percentages[0]);
        println!("failhigh good tactical {:5.2}%", type_percentages[1]);
        println!("failhigh killer1       {:5.2}%", type_percentages[2]);
        println!("failhigh killer2       {:5.2}%", type_percentages[3]);
        println!("failhigh countermove   {:5.2}%", type_percentages[4]);
        println!("failhigh good quiet    {:5.2}%", type_percentages[5]);
        println!("failhigh bad quiet     {:5.2}%", type_percentages[6]);
    }
}

#[cfg(test)]
mod tests {
    #![allow(unused_imports)]
    use super::Control;
    use std::{
        array,
        sync::atomic::{AtomicBool, AtomicU64},
    };

    use crate::{
        chess::board::Board,
        evaluation::{mate_in, mated_in},
        nnue::network::NNUEParams,
        search::search_position,
        threadlocal::ThreadData,
        threadpool,
        timemgmt::{SearchLimit, TimeManager},
        transpositiontable::Cache,
        util::MEGABYTE,
    };

    #[cfg(test)] // while running tests, we don't want multiple concurrent searches
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[cfg_attr(miri, ignore)] // too slow.
    fn go_mate_in_2_white() {
        let guard = TEST_LOCK.lock().unwrap();

        let position =
            Board::from_fen("r1b2bkr/ppp3pp/2n5/3qp3/2B5/8/PPPP1PPP/RNB1K2R w KQ - 0 9").unwrap();
        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let pool = threadpool::make_worker_threads(1);
        let mut cache = Cache::new();
        cache.resize(MEGABYTE, &pool);
        let nnue_params = NNUEParams::decompress_and_alloc().unwrap();
        let mut t = Box::new(ThreadData::new(
            0,
            position,
            cache.view(),
            nnue_params,
            &stopped,
            &nodes,
            &tbhits,
            &control,
        ));
        t.info.clock = TimeManager::default_with_limit(SearchLimit::mate_in(2));
        let (value, mov) = search_position(&pool, array::from_mut(&mut t));

        assert!(matches!(
            t.board
                .san(mov.unwrap())
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("Bxd5+")
        ));
        assert_eq!(value, mate_in(3)); // 3 ply because we're mating.

        drop(guard);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // too slow.
    fn go_mated_in_2_white() {
        let guard = TEST_LOCK.lock().unwrap();

        let position =
            Board::from_fen("r1bq1bkr/ppp3pp/2n5/3Qp3/2B5/8/PPPP1PPP/RNB1K2R b KQ - 0 8").unwrap();
        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let pool = threadpool::make_worker_threads(1);
        let mut cache = Cache::new();
        cache.resize(MEGABYTE, &pool);
        let nnue_params = NNUEParams::decompress_and_alloc().unwrap();
        let mut t = Box::new(ThreadData::new(
            0,
            position,
            cache.view(),
            nnue_params,
            &stopped,
            &nodes,
            &tbhits,
            &control,
        ));
        t.info.clock = TimeManager::default_with_limit(SearchLimit::mate_in(2));
        let (value, mov) = search_position(&pool, array::from_mut(&mut t));

        assert!(matches!(
            t.board
                .san(mov.unwrap())
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("Qxd5")
        ));
        assert_eq!(value, mate_in(4)); // 4 ply (and positive) because white mates but it's black's turn.

        drop(guard);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // too slow.
    fn go_mated_in_2_black() {
        let guard = TEST_LOCK.lock().unwrap();

        let position =
            Board::from_fen("rnb1k2r/pppp1ppp/8/2b5/3qP3/P1N5/1PP3PP/R1BQ1BKR w kq - 0 9").unwrap();
        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let pool = threadpool::make_worker_threads(1);
        let mut cache = Cache::new();
        cache.resize(MEGABYTE, &pool);
        let nnue_params = NNUEParams::decompress_and_alloc().unwrap();
        let mut t = Box::new(ThreadData::new(
            0,
            position,
            cache.view(),
            nnue_params,
            &stopped,
            &nodes,
            &tbhits,
            &control,
        ));
        t.info.clock = TimeManager::default_with_limit(SearchLimit::mate_in(2));
        let (value, mov) = search_position(&pool, array::from_mut(&mut t));

        assert!(matches!(
            t.board
                .san(mov.unwrap())
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("Qxd4")
        ));
        assert_eq!(value, -mate_in(4)); // 4 ply (and negative) because black mates but it's white's turn.

        drop(guard);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // too slow.
    fn go_mate_in_2_black() {
        let guard = TEST_LOCK.lock().unwrap();

        let position =
            Board::from_fen("rnb1k2r/pppp1ppp/8/2b5/3QP3/P1N5/1PP3PP/R1B2BKR b kq - 0 9").unwrap();
        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let pool = threadpool::make_worker_threads(1);
        let mut cache = Cache::new();
        cache.resize(MEGABYTE, &pool);
        let nnue_params = NNUEParams::decompress_and_alloc().unwrap();
        let mut t = Box::new(ThreadData::new(
            0,
            position,
            cache.view(),
            nnue_params,
            &stopped,
            &nodes,
            &tbhits,
            &control,
        ));
        t.info.clock = TimeManager::default_with_limit(SearchLimit::mate_in(2));
        let (value, mov) = search_position(&pool, array::from_mut(&mut t));

        assert!(matches!(
            t.board
                .san(mov.unwrap())
                .as_ref()
                .map(ToString::to_string)
                .as_deref(),
            Some("Bxd4+")
        ));
        assert_eq!(value, -mate_in(3)); // 3 ply because we're mating.

        drop(guard);
    }

    #[test]
    fn check_up_handles_isready_without_stopping() {
        use super::{SearchInfo, StdinQueue};
        use std::sync::{Mutex, atomic::Ordering, mpsc};

        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let (tx, rx) = mpsc::channel();
        let queue = Mutex::new(StdinQueue::new(rx));
        let mut info = SearchInfo::new(&stopped, &nodes, &tbhits, &control);
        info.set_stdin(&queue);

        tx.send("isready".to_string()).unwrap();

        assert!(!info.check_up());
        assert!(!stopped.load(Ordering::SeqCst));
        assert!(!control.quit.load(Ordering::SeqCst));
        assert!(queue.lock().unwrap().try_pop_front().is_none());
    }

    #[test]
    fn check_up_preserves_non_stop_commands_in_fifo_order() {
        use super::{SearchInfo, StdinQueue};
        use std::sync::{Mutex, atomic::Ordering, mpsc};

        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(0);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let (tx, rx) = mpsc::channel();
        let queue = Mutex::new(StdinQueue::new(rx));
        let mut info = SearchInfo::new(&stopped, &nodes, &tbhits, &control);
        info.set_stdin(&queue);

        tx.send("isready".to_string()).unwrap();
        tx.send("position startpos moves e2e4".to_string()).unwrap();
        tx.send("go depth 1".to_string()).unwrap();

        assert!(info.check_up());
        assert!(stopped.load(Ordering::SeqCst));
        assert!(!control.quit.load(Ordering::SeqCst));

        let mut locked = queue.lock().unwrap();
        assert_eq!(locked.recv().unwrap(), "position startpos moves e2e4");
        assert_eq!(locked.recv().unwrap(), "go depth 1");
    }

    #[test]
    fn check_up_does_not_consume_stdin_when_clock_already_expired() {
        use super::{SearchInfo, StdinQueue};
        use std::sync::{Mutex, atomic::Ordering, mpsc};

        let stopped = AtomicBool::new(false);
        let nodes = AtomicU64::new(10);
        let tbhits = AtomicU64::new(0);
        let control = Control::default();
        let (tx, rx) = mpsc::channel();
        let queue = Mutex::new(StdinQueue::new(rx));
        let mut info = SearchInfo::new(&stopped, &nodes, &tbhits, &control);
        info.clock = TimeManager::default_with_limit(SearchLimit::Nodes(5));
        info.set_stdin(&queue);

        tx.send("ucinewgame".to_string()).unwrap();

        assert!(info.check_up());
        assert!(stopped.load(Ordering::SeqCst));
        assert_eq!(queue.lock().unwrap().recv().unwrap(), "ucinewgame");
    }
}
