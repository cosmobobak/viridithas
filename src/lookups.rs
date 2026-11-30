// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::cast_possible_truncation)]

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::Context;

use crate::rng::XorShiftState;

/// Implements a C-style for loop, for use in const fn.
#[macro_export]
macro_rules! cfor {
    ($init: stmt; $cond: expr; $step: expr; $body: block) => {
        {
            $init
            #[allow(while_true)]
            while $cond {
                $body;

                $step;
            }
        }
    }
}

#[allow(clippy::type_complexity)]
const fn init_hash_keys() -> ([[u64; 64]; 12], [u64; 64], [u64; 16], u64, [u64; 256]) {
    let mut state = XorShiftState::new();
    let mut piece_keys = [[0; 64]; 12];
    cfor!(let mut index = 0; index < 12; index += 1; {
        // pointless repermutation to cope
        // with old behaviour - we used to
        // encode Piece as colour * 6 + piece_type,
        // but now we use colour | piece_type << 1.
        // This step keeps the same keys as before.
        let c = (index >= 6) as usize;
        let p = index % 6;
        let index = c | p << 1;
        cfor!(let mut sq = 0; sq < 64; sq += 1; {
            let key;
            (key, state) = state.next_self();
            piece_keys[index][sq] = key;
        });
    });
    let mut ep_keys = [0; 64];
    cfor!(let mut sq = 0; sq < 64; sq += 1; {
        let key;
        (key, state) = state.next_self();
        ep_keys[sq] = key;
    });
    let mut castle_keys = [0; 16];
    cfor!(let mut index = 0; index < 16; index += 1; {
        let key;
        (key, state) = state.next_self();
        castle_keys[index] = key;
    });
    let key;
    (key, state) = state.next_self();
    let side_key = key;
    let mut halfmove_clock_keys = [0; 256];
    cfor!(let mut i = 14; i < 256 - 8; i += 8; {
        let key;
        (key, state) = state.next_self();
        cfor!(let mut j = 0; j < 8; j += 1; {
            halfmove_clock_keys[i + j] = key;
        });
    });

    (
        piece_keys,
        ep_keys,
        castle_keys,
        side_key,
        halfmove_clock_keys,
    )
}

pub static PIECE_KEYS: [[u64; 64]; 12] = init_hash_keys().0;
pub static EP_KEYS: [u64; 64] = init_hash_keys().1;
pub static CASTLE_KEYS: [u64; 16] = init_hash_keys().2;
pub const SIDE_KEY: u64 = init_hash_keys().3;
pub static HM_CLOCK_KEYS: [u64; 256] = init_hash_keys().4;
pub static PAWN_KEYS: [[[[u64; 2]; 2]; 64]; 2] = init_pawn_keys();

const fn init_pawn_keys() -> [[[[u64; 2]; 2]; 64]; 2] {
    let piece_keys = init_hash_keys().0;
    let mut keys = [[[[0; 2]; 2]; 64]; 2];

    cfor!(let mut colour = 0; colour < 2; colour += 1; {
        cfor!(let mut sq = 0; sq < 64; sq += 1; {
            cfor!(let mut pov = 0; pov < 2; pov += 1; {
                cfor!(let mut mirror = 0; mirror < 2; mirror += 1; {
                    keys[colour][sq][pov][mirror] =
                        piece_keys[colour ^ pov][sq ^ (56 * pov) ^ (7 * mirror)];
                });
            });
        });
    });
    keys
}

pub fn dump_keys(output: &Path) -> anyhow::Result<()> {
    let output_file = File::create(output)
        .with_context(|| format!("Failed to create file at {}", output.display()))?;
    let mut writer = BufWriter::new(output_file);
    // SAFETY: look,
    let slice = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&PIECE_KEYS).cast::<u8>(),
            size_of_val(&PIECE_KEYS),
        )
    };
    writer.write_all(slice)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_piece_keys_different() {
        use crate::lookups::PIECE_KEYS;
        let mut hashkeys = PIECE_KEYS.iter().flat_map(|&k| k).collect::<Vec<u64>>();
        hashkeys.sort_unstable();
        let len_before = hashkeys.len();
        hashkeys.dedup();
        let len_after = hashkeys.len();
        assert_eq!(len_before, len_after);
    }

    #[test]
    fn all_castle_keys_different() {
        use crate::lookups::CASTLE_KEYS;
        let mut hashkeys = CASTLE_KEYS.to_vec();
        hashkeys.sort_unstable();
        let len_before = hashkeys.len();
        hashkeys.dedup();
        let len_after = hashkeys.len();
        assert_eq!(len_before, len_after);
    }
}
