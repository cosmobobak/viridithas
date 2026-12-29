// SPDX-License-Identifier: AGPL-3.0-only

use std::ops::{Deref, DerefMut};

use crate::{
    chess::piece::Colour,
    search::parameters::{Config, HistoryConfig},
};

#[inline]
pub fn history_bonus(conf: &HistoryConfig, depth: i32) -> i32 {
    i32::min(conf.bonus_mul * depth + conf.bonus_offset, conf.bonus_max)
}

#[inline]
pub fn history_malus(conf: &HistoryConfig, depth: i32) -> i32 {
    i32::min(conf.malus_mul * depth + conf.malus_offset, conf.malus_max)
}

#[inline]
pub fn history_delta(conf: &HistoryConfig, depth: i32, good: bool) -> i32 {
    if good {
        history_bonus(conf, depth)
    } else {
        -history_malus(conf, depth)
    }
}

pub const MAX_HISTORY: i32 = i16::MAX as i32 / 2;
pub const CORRECTION_HISTORY_SIZE: usize = 16_384;
pub const CORRECTION_HISTORY_MAX: i32 = 1024;
pub const CORRECTION_ERROR_MAX: i32 = 400;
pub const CORRECTION_ERROR_UNIT: i32 = 16;
pub const HASH_HISTORY_SIZE: usize = 1024;

#[inline]
pub fn update_history(val: &mut i16, delta: i32) {
    gravity_update::<MAX_HISTORY>(val, delta);
}

#[inline]
pub fn update_cont_history(val: &mut i16, sum: i32, delta: i32) {
    gravity_update_with_modulator::<MAX_HISTORY>(val, sum, delta);
}

#[inline]
pub fn update_correction(val: &mut i16, delta: i32) {
    gravity_update::<CORRECTION_HISTORY_MAX>(val, delta);
}

#[inline]
fn gravity_update<const MAX: i32>(val: &mut i16, delta: i32) {
    gravity_update_with_modulator::<MAX>(val, i32::from(*val), delta);
}

#[inline]
fn gravity_update_with_modulator<const MAX: i32>(val: &mut i16, modulator: i32, delta: i32) {
    #![allow(clippy::cast_possible_truncation)]
    const { assert!(MAX < i16::MAX as i32 * 3 / 4) }
    let new = i32::from(*val) + delta - modulator * delta.abs() / MAX;
    *val = i32::clamp(new, -MAX, MAX) as i16;
}

#[repr(transparent)]
pub struct PieceToTable {
    table: [[i16; 64]; 12],
}

impl Deref for PieceToTable {
    type Target = [[i16; 64]; 12];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for PieceToTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[repr(transparent)]
pub struct FromToTable {
    table: [[i16; 64]; 64],
}

impl Deref for FromToTable {
    type Target = [[i16; 64]; 64];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for FromToTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[repr(transparent)]
pub struct ThreatsHistoryTable<T> {
    table: [[T; 2]; 2],
}

impl<T> ThreatsHistoryTable<T> {
    pub fn boxed() -> Box<Self> {
        #![allow(clippy::cast_ptr_alignment)]
        // SAFETY: we're allocating a zeroed block of memory, and then casting it to a Box<Self>
        // this is fine! because [[HistoryTable; 64]; 12] is just a bunch of i16s
        // at base, which are fine to zero-out.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }
    pub fn get_mut(&mut self, threat_from: bool, threat_to: bool) -> &mut T {
        &mut self.table[usize::from(threat_from)][usize::from(threat_to)]
    }
}

impl ThreatsHistoryTable<PieceToTable> {
    pub fn clear(&mut self) {
        for sub_table in self.table.as_flattened_mut() {
            sub_table.table.as_flattened_mut().fill(0);
        }
    }
}

impl ThreatsHistoryTable<FromToTable> {
    pub fn clear(&mut self) {
        for sub_table in self.table.as_flattened_mut() {
            sub_table.table.as_flattened_mut().fill(0);
        }
    }
}

impl<T> Deref for ThreatsHistoryTable<T> {
    type Target = [[T; 2]; 2];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl<T> DerefMut for ThreatsHistoryTable<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[repr(transparent)]
pub struct CaptureHistoryTable {
    table: [[PieceToTable; 6]; 2],
}

impl CaptureHistoryTable {
    pub fn boxed() -> Box<Self> {
        #![allow(clippy::cast_ptr_alignment)]
        // SAFETY: we're allocating a zeroed block of memory, and then casting it to a Box<Self>
        // this is fine! because [[HistoryTable; 64]; 12] is just a bunch of i16s
        // at base, which are fine to zero-out.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    pub fn clear(&mut self) {
        for sub_table in self.table.as_flattened_mut() {
            sub_table.table.as_flattened_mut().fill(0);
        }
    }
}

impl Deref for CaptureHistoryTable {
    type Target = [[PieceToTable; 6]; 2];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for CaptureHistoryTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[repr(transparent)]
pub struct DoubleHistoryTable {
    table: [[PieceToTable; 64]; 12],
}

impl DoubleHistoryTable {
    pub fn boxed() -> Box<Self> {
        #![allow(clippy::cast_ptr_alignment)]
        // SAFETY: we're allocating a zeroed block of memory, and then casting it to a Box<Self>
        // this is fine! because [[HistoryTable; 64]; 12] is just a bunch of i16s
        // at base, which are fine to zero-out.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    pub fn clear(&mut self) {
        for sub_table in self.table.as_flattened_mut() {
            sub_table.table.as_flattened_mut().fill(0);
        }
    }
}

impl Deref for DoubleHistoryTable {
    type Target = [[PieceToTable; 64]; 12];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for DoubleHistoryTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[repr(transparent)]
pub struct HashHistoryTable {
    table: [PieceToTable; HASH_HISTORY_SIZE],
}

impl HashHistoryTable {
    pub fn boxed() -> Box<Self> {
        #![allow(clippy::cast_ptr_alignment)]
        // SAFETY: we're allocating a zeroed block of memory, and then casting it to a Box<Self>
        // this is fine! because [HistoryTable; HASH_HISTORY_SIZE] is just a bunch of i16s
        // at base, which are fine to zero-out.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    pub fn clear(&mut self) {
        for sub_table in &mut self.table {
            sub_table.table.as_flattened_mut().fill(0);
        }
    }
}

impl Deref for HashHistoryTable {
    type Target = [PieceToTable; HASH_HISTORY_SIZE];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for HashHistoryTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct CorrectionState {
    value: i16,
    error: i16,
}

impl CorrectionState {
    #![allow(clippy::cast_possible_truncation)]

    fn update(&mut self, bonus: i32, error: i32) {
        const { assert!((CORRECTION_ERROR_MAX + 1) * CORRECTION_ERROR_UNIT <= i16::MAX as i32) }
        update_correction(&mut self.value, bonus);
        let abs_err = error.abs().min(CORRECTION_ERROR_MAX);
        self.error += (abs_err - i32::from(self.error) / CORRECTION_ERROR_UNIT) as i16;
    }

    fn correction(self, scale: i32, offset: i32) -> i16 {
        let error = i32::from(self.error) / CORRECTION_ERROR_UNIT;
        let weighted = i32::from(self.value) * scale / (offset + error);
        weighted.clamp(-i32::from(i16::MAX), i32::from(i16::MAX)) as i16
    }
}

#[repr(C)]
pub struct CorrectionHistoryTable {
    // TODO: Figure out if it’s faster to just ditch this and recompute on probe.
    table: [[i16; 2]; CORRECTION_HISTORY_SIZE],
    state: [[CorrectionState; 2]; CORRECTION_HISTORY_SIZE],
}

impl CorrectionHistoryTable {
    pub fn boxed() -> Box<Self> {
        #![allow(clippy::cast_ptr_alignment)]
        // SAFETY: we're allocating a zeroed block of memory, and then casting it to a Box<Self>
        // this is fine! because a CorrectionHistoryTable is just a bunch of i16s
        // at base, which are fine to zero-out.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    pub fn clear(&mut self) {
        self.table.as_flattened_mut().fill(0);
        self.state
            .as_flattened_mut()
            .fill(CorrectionState::default());
    }

    /// Use the top bit to construct a sign.
    ///
    /// Removes collision bias as in <https://arxiv.org/pdf/0902.2206>
    const fn sign(key: u64) -> i64 {
        1 - 2 * (key >> 63).cast_signed()
    }

    #[expect(clippy::cast_possible_truncation)]
    pub fn get(&self, side: Colour, key: u64) -> i64 {
        i64::from(self.table[(key % CORRECTION_HISTORY_SIZE as u64) as usize][side])
            * Self::sign(key)
    }

    #[expect(clippy::cast_possible_truncation)]
    pub fn update(&mut self, conf: &Config, side: Colour, key: u64, bonus: i32, error: i32) {
        let index = (key % CORRECTION_HISTORY_SIZE as u64) as usize;
        let state = &mut self.state[index][side];
        state.update(bonus * Self::sign(key) as i32, error);
        self.table[index][side] =
            state.correction(conf.corrhist_error_scale, conf.corrhist_error_offset);
    }
}

impl Deref for CorrectionHistoryTable {
    type Target = [[i16; 2]; CORRECTION_HISTORY_SIZE];

    fn deref(&self) -> &Self::Target {
        &self.table
    }
}

impl DerefMut for CorrectionHistoryTable {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.table
    }
}
