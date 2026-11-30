// SPDX-License-Identifier: AGPL-3.0-only

use std::{
    fmt::{Debug, Display},
    fs::{File, OpenOptions},
    hash::Hasher,
    io::{BufReader, BufWriter, Write},
    mem::size_of,
    ops::Deref,
    path::Path,
    sync::{LazyLock, Mutex, OnceLock},
    time::Duration,
};

use anyhow::Context;
use arrayvec::ArrayVec;
use memmap2::Mmap;
use ruzstd::decoding::StreamingDecoder;

use crate::{
    chess::{
        board::Board,
        piece::{Black, Col, Colour, Piece, PieceType, White},
        piecelayout::PieceLayout,
        squareset::SquareSet,
        types::Square,
    },
    image::{self, Image},
    nnue,
    util::{Align, ArrayChunks, MAX_DEPTH, MEGABYTE},
};

use super::accumulator::{self, Accumulator};

pub mod feature;
pub mod layers;
pub mod pawn_updates;
pub mod threat_updates;

/// The embedded neural network parameters.
pub static EMBEDDED_NNUE: &[u8] = include_bytes_aligned!("../../viridithas.nnue.zst");

/// Whether the embedded network can be used verbatim.
pub const EMBEDDED_NNUE_VERBATIM: bool = false;
// Assertion for correctness of the embedded network:
const _: () = assert!(!EMBEDDED_NNUE_VERBATIM || EMBEDDED_NNUE.len() == size_of::<NNUEParams>());
/// Whether to perform the king-plane merging optimisation.
pub const MERGE_KING_PLANES: bool = true;
/// Whether the unquantised network has a feature factoriser.
pub const UNQUANTISED_HAS_FACTORISER: bool = false;

/// The number of features present in PSQT part of the input.
pub const PSQT_FEATURES: usize = (12 - MERGE_KING_PLANES as usize) * 64;
/// The number of features for pawn-pawn relations.
pub const PAWN_TUPLE_FEATURES: usize = 96 * 95 / 2;
/// The number of features for threats.
pub const THREAT_FEATURES: usize = 59808;
/// The number of separable pawn hash bucket features.
pub const PAWNGRAM_FEATURES: usize = 1 << 14;
/// The number of features present in the ti + pp part of the input.
pub const TIPP_FEATURES: usize = THREAT_FEATURES + PAWN_TUPLE_FEATURES;

pub const L0_OUT: usize = 1024;
pub const ACC_LEN: usize = L0_OUT * 2 / 2;
pub const L1_IN: usize = ACC_LEN * 2 / 2;
pub const L1_OUT: usize = 32;
pub const L2_IN: usize = 32;
pub const L2_OUT: usize = 32;
pub const L3_IN: usize = 32;

/// The amount to scale the output of the network by.
/// This is to allow for the sigmoid activation to differentiate positions with
/// a small difference in evaluation.
pub const SCALE: i32 = 240;
/// The number of output heads.
pub const HEADS: usize = 1;
/// The quantisation factor for the feature transformer weights.
const QA: i16 = 255;
/// The quantisation factor for the L1 weights.
const QB: i16 = 64;
/// Chunking constant for l1
pub const L1_CHUNK_PER_32: usize = size_of::<i32>() / size_of::<i8>();

#[cfg(target_feature = "avx512f")]
pub const PACK_REGS: usize = 8;
#[cfg(target_feature = "neon")]
pub const PACK_REGS: usize = 2;
#[cfg(not(any(target_feature = "avx512f", target_feature = "neon")))]
pub const PACK_REGS: usize = 4;

const _: () = assert!(PACK_REGS * 8 == nnue::simd::I16_CHUNK * 2);

pub const PACK_ORDER: [usize; PACK_REGS] = {
    let mut order = [0; PACK_REGS];
    let half = PACK_REGS / 2;
    let mut i = 0;
    while i < half {
        order[i] = 2 * i;
        order[half + i] = 2 * i + 1;
        i += 1;
    }
    order
};

/// The structure of the king-buckets.
#[rustfmt::skip]
const HALF_BUCKET_MAP: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];
/// The number of buckets in the feature transformer.
pub const BUCKETS: usize = max!(HALF_BUCKET_MAP) + 1;
/// The number of output buckets
pub const OUTPUT_BUCKETS: usize = 8;
/// The mapping from square to bucket.
const BUCKET_MAP: [usize; 64] = {
    let mut map = [0; 64];
    let mut row = 0;
    while row < 8 {
        let mut col = 0;
        while col < 4 {
            let mirrored = 7 - col;
            map[row * 8 + col] = HALF_BUCKET_MAP[row * 4 + col];
            map[row * 8 + mirrored] = HALF_BUCKET_MAP[row * 4 + col] + BUCKETS;
            col += 1;
        }
        row += 1;
    }
    map
};

/// Get index into the output layer given a board state.
pub fn output_bucket(pos: &Board) -> usize {
    #![allow(clippy::cast_possible_truncation)]
    const DIVISOR: usize = usize::div_ceil(32, OUTPUT_BUCKETS);
    (pos.state.bbs.occupied().count() as usize - 2) / DIVISOR
}

pub fn nnue_checksum() -> u64 {
    let mut hasher = fxhash::FxHasher::default();
    hasher.write(EMBEDDED_NNUE);
    for index in REPERMUTE_INDICES {
        hasher.write_usize(index);
    }
    for index in PACK_ORDER {
        hasher.write_usize(index);
    }
    hasher.finish()
}

/// Struct representing the floating-point parameter file emitted by bullet.
#[rustfmt::skip]
#[repr(C)]
struct UnquantisedNetwork {
    l0_aux:        [f32; TIPP_FEATURES * L0_OUT],
    l0_pawngram:   [f32; PAWNGRAM_FEATURES * L0_OUT],
    // extra bucket for the feature-factoriser.
    l0_weights:    [f32; 12 * 64 * L0_OUT * (BUCKETS + UNQUANTISED_HAS_FACTORISER as usize)],
    l0_biases:     [f32; L0_OUT],
    l1_weights:  [[[f32; L1_OUT]; OUTPUT_BUCKETS]; L1_IN],
    l1_biases:    [[f32; L1_OUT]; OUTPUT_BUCKETS],
    l2x_weights: [[[f32; L2_OUT * 2]; OUTPUT_BUCKETS]; L2_IN],
    l2f_weights:  [[f32; L2_OUT * 2]; L2_IN],
    l2x_biases:   [[f32; L2_OUT * 2]; OUTPUT_BUCKETS],
    l2f_biases:    [f32; L2_OUT * 2],
    l3x_weights: [[[f32; HEADS]; OUTPUT_BUCKETS]; L3_IN],
    l3f_weights:  [[f32; HEADS]; L3_IN],
    l3x_biases:   [[f32; HEADS]; OUTPUT_BUCKETS],
    l3f_biases:    [f32; HEADS],
}

/// The floating-point parameters of the network, after de-factorisation.
#[rustfmt::skip]
#[repr(C)]
struct MergedNetwork {
    l0_aux:       [f32; TIPP_FEATURES * L0_OUT],
    l0_pawngram:  [f32; PAWNGRAM_FEATURES * L0_OUT],
    l0_weights:   [f32; 12 * 64 * L0_OUT * BUCKETS],
    l0_biases:    [f32; L0_OUT],
    l1_weights: [[[f32; L1_OUT]; OUTPUT_BUCKETS]; L1_IN],
    l1_biases:   [[f32; L1_OUT]; OUTPUT_BUCKETS],
    l2_weights: [[[f32; L2_OUT * 2]; OUTPUT_BUCKETS]; L2_IN],
    l2_biases:   [[f32; L2_OUT * 2]; OUTPUT_BUCKETS],
    l3_weights: [[[f32; HEADS]; OUTPUT_BUCKETS]; L3_IN],
    l3_biases:   [[f32; HEADS]; OUTPUT_BUCKETS],
}

/// A quantised network file, for compressed embedding.
#[rustfmt::skip]
#[repr(C)]
#[derive(PartialEq, Debug)]
struct QuantisedNetwork {
    l0_aux:       [ i8; TIPP_FEATURES * L0_OUT],
    // TODO: Should this be i8-quantised?
    l0_pawngram:  [i16; PAWNGRAM_FEATURES * L0_OUT],
    l0_weights:   [i16; PSQT_FEATURES * L0_OUT * BUCKETS],
    l0_biases:    [i16; L0_OUT],
    l1_weights: [[[ i8; L1_OUT]; OUTPUT_BUCKETS]; L1_IN],
    l1_biases:   [[f32; L1_OUT]; OUTPUT_BUCKETS],
    l2_weights: [[[f32; L2_OUT * 2]; OUTPUT_BUCKETS]; L2_IN],
    l2_biases:   [[f32; L2_OUT * 2]; OUTPUT_BUCKETS],
    l3_weights: [[[f32; HEADS]; OUTPUT_BUCKETS]; L3_IN],
    l3_biases:   [[f32; HEADS]; OUTPUT_BUCKETS],
}

/// The parameters of viri's neural network, quantised and permuted
/// for efficient SIMD inference.
#[rustfmt::skip]
#[repr(C)]
pub struct NNUEParams {
    pub l0_aux:       Align<[ i8; TIPP_FEATURES * L0_OUT]>,
    // TODO: Should this be i8-quantised?
    pub l0_pawngram:  Align<[i16; L0_OUT * PAWNGRAM_FEATURES]>,
    pub l0_weights:   Align<[i16; PSQT_FEATURES * L0_OUT * BUCKETS]>,
    pub l0_biases:    Align<[i16; L0_OUT]>,
    pub l1_weights:  [Align<[ i8; L1_IN * L1_OUT]>; OUTPUT_BUCKETS],
    pub l1_bias:     [Align<[f32; L1_OUT]>; OUTPUT_BUCKETS],
    pub l2_weights:  [Align<[f32; L2_IN * (L2_OUT * 2)]>; OUTPUT_BUCKETS],
    pub l2_bias:     [Align<[f32; L2_OUT * 2]>; OUTPUT_BUCKETS],
    pub l3_weights: [[Align<[f32; L3_IN]>; HEADS]; OUTPUT_BUCKETS],
    pub l3_bias:           [[f32; HEADS]; OUTPUT_BUCKETS],
}

// const REPERMUTE_INDICES: [usize; L1_IN / 2] = {
//     let mut indices = [0; L1_IN / 2];
//     let mut i = 0;
//     while i < L1_IN / 2 {
//         indices[i] = i;
//         i += 1;
//     }
//     indices
// };

const REPERMUTE_INDICES: [usize; L1_IN / 2] = [
    90, 389, 169, 129, 124, 128, 379, 114, 494, 444, 137, 434, 26, 175, 176, 102, 432, 280, 205,
    301, 17, 84, 316, 439, 451, 226, 349, 103, 314, 442, 69, 483, 75, 89, 250, 290, 331, 367, 144,
    376, 21, 344, 406, 273, 225, 59, 195, 373, 201, 450, 362, 480, 165, 358, 131, 185, 459, 281,
    346, 497, 319, 166, 475, 110, 403, 390, 383, 53, 399, 423, 481, 147, 11, 70, 268, 345, 435,
    308, 125, 3, 467, 14, 413, 421, 337, 52, 107, 16, 429, 242, 153, 369, 93, 33, 158, 159, 355,
    469, 414, 188, 350, 247, 168, 321, 347, 46, 86, 339, 510, 463, 445, 447, 130, 200, 212, 172,
    461, 19, 151, 315, 266, 34, 239, 400, 81, 441, 473, 80, 285, 306, 471, 57, 49, 395, 386, 424,
    412, 139, 112, 501, 291, 233, 279, 249, 48, 240, 375, 1, 115, 479, 465, 325, 364, 307, 31, 51,
    23, 189, 335, 64, 78, 504, 28, 104, 370, 245, 45, 334, 220, 366, 8, 254, 122, 464, 161, 305,
    236, 440, 120, 40, 484, 109, 378, 410, 72, 187, 73, 98, 385, 472, 478, 329, 145, 271, 324, 258,
    384, 371, 388, 24, 113, 320, 323, 415, 407, 146, 164, 394, 365, 63, 162, 106, 216, 160, 311,
    409, 68, 156, 490, 270, 121, 36, 65, 7, 96, 336, 500, 192, 136, 453, 278, 431, 436, 261, 213,
    38, 487, 356, 174, 149, 433, 190, 299, 198, 132, 259, 374, 506, 351, 138, 456, 437, 382, 180,
    488, 341, 489, 303, 154, 263, 118, 155, 231, 134, 148, 330, 2, 10, 243, 246, 206, 20, 244, 142,
    283, 248, 211, 126, 256, 179, 222, 260, 295, 502, 44, 99, 276, 430, 402, 79, 310, 42, 232, 508,
    74, 202, 267, 101, 457, 462, 507, 470, 217, 416, 237, 343, 214, 0, 92, 492, 312, 503, 18, 401,
    50, 181, 218, 408, 304, 35, 177, 326, 396, 193, 182, 178, 25, 327, 499, 292, 398, 238, 170,
    264, 71, 454, 184, 317, 309, 253, 380, 91, 333, 348, 425, 88, 491, 173, 163, 511, 141, 194,
    485, 105, 97, 466, 392, 476, 100, 9, 241, 6, 300, 322, 191, 37, 29, 405, 443, 30, 287, 223,
    391, 41, 360, 458, 397, 83, 13, 419, 452, 95, 313, 468, 352, 234, 219, 62, 54, 208, 255, 135,
    393, 277, 22, 252, 140, 474, 477, 338, 224, 152, 377, 297, 361, 67, 482, 197, 85, 87, 460, 455,
    428, 262, 229, 486, 449, 282, 127, 368, 186, 411, 15, 60, 298, 354, 509, 183, 269, 272, 123,
    294, 150, 332, 493, 498, 94, 167, 209, 47, 353, 116, 496, 446, 227, 505, 342, 265, 77, 340, 76,
    448, 55, 207, 363, 108, 82, 418, 210, 251, 427, 4, 215, 143, 196, 420, 61, 381, 286, 318, 422,
    171, 32, 417, 119, 359, 43, 204, 228, 387, 157, 275, 66, 284, 438, 426, 274, 5, 27, 257, 296,
    289, 372, 328, 357, 133, 404, 235, 293, 302, 288, 230, 111, 39, 12, 58, 495, 203, 56, 221, 199,
    117,
];

impl UnquantisedNetwork {
    /// Convert a parameter file generated by bullet into a merged parameter set,
    /// for further processing or for resuming training in a more efficient format.
    #[expect(clippy::too_many_lines)]
    fn merge(&self) -> Box<MergedNetwork> {
        #![allow(clippy::similar_names)]

        let mut net = MergedNetwork::zeroed();
        let buckets = self.l0_weights.chunks_exact_const::<{ 12 * 64 * L0_OUT }>();

        let alternate_buffer;
        let (factoriser, buckets) = if UNQUANTISED_HAS_FACTORISER {
            buckets.split_first().unwrap()
        } else {
            alternate_buffer = vec![0.0; 12 * 64 * L0_OUT];
            (alternate_buffer.as_array().unwrap(), buckets)
        };
        let target_buckets = net
            .l0_weights
            .chunks_exact_const_mut::<{ 12 * 64 * L0_OUT }>();
        for (src_bucket, tgt_bucket) in buckets.iter().zip(target_buckets) {
            for piece in Piece::all() {
                for sq in Square::all() {
                    let i = feature::psqt_index_full(
                        Colour::White,
                        Square::A1,
                        PsqtFeatureUpdate { sq, piece },
                    );
                    let j = feature::psqt_index_full(
                        Colour::White,
                        Square::A1,
                        PsqtFeatureUpdate { sq, piece },
                    );
                    let src = &src_bucket[i * L0_OUT..i * L0_OUT + L0_OUT];
                    let fac_src = &factoriser[i * L0_OUT..i * L0_OUT + L0_OUT];
                    let tgt = &mut tgt_bucket[j * L0_OUT..j * L0_OUT + L0_OUT];
                    for ((src, fac_src), tgt) in src.iter().zip(fac_src).zip(tgt) {
                        *tgt = *src + *fac_src;
                    }
                }
            }
        }

        // copy the threat + pawn pair weights
        for i in 0..TIPP_FEATURES * L0_OUT {
            net.l0_aux[i] = self.l0_aux[i];
        }

        // copy the pawngram weights
        for i in 0..PAWNGRAM_FEATURES * L0_OUT {
            net.l0_pawngram[i] = self.l0_pawngram[i];
        }

        // copy the biases
        net.l0_biases.copy_from_slice(&self.l0_biases);
        // copy the L1 weights
        for i in 0..L1_IN {
            for bucket in 0..OUTPUT_BUCKETS {
                for j in 0..L1_OUT {
                    net.l1_weights[i][bucket][j] = self.l1_weights[i][bucket][j];
                }
            }
        }
        // copy the L1 biases
        for i in 0..L1_OUT {
            for bucket in 0..OUTPUT_BUCKETS {
                net.l1_biases[bucket][i] = self.l1_biases[bucket][i];
            }
        }
        // copy the L2 weights
        for i in 0..L2_IN {
            for bucket in 0..OUTPUT_BUCKETS {
                for j in 0..L2_OUT * 2 {
                    net.l2_weights[i][bucket][j] =
                        self.l2x_weights[i][bucket][j] + self.l2f_weights[i][j];
                }
            }
        }
        // copy the L2 biases
        for i in 0..L2_OUT * 2 {
            for bucket in 0..OUTPUT_BUCKETS {
                net.l2_biases[bucket][i] = self.l2x_biases[bucket][i] + self.l2f_biases[i];
            }
        }
        // copy the L3 weights
        for i in 0..L3_IN {
            for bucket in 0..OUTPUT_BUCKETS {
                for head in 0..HEADS {
                    net.l3_weights[i][bucket][head] =
                        self.l3x_weights[i][bucket][head] + self.l3f_weights[i][head];
                }
            }
        }
        // copy the L3 biases
        for head in 0..HEADS {
            for i in 0..OUTPUT_BUCKETS {
                net.l3_biases[i][head] = self.l3x_biases[i][head] + self.l3f_biases[head];
            }
        }

        let range = |slice: &[f32]| {
            let init = (f32::INFINITY, f32::NEG_INFINITY);
            slice
                .iter()
                .copied()
                .fold(init, |(min, max), v| (min.min(v), max.max(v)))
        };

        let (l0w_min, l0w_max) = range(&net.l0_weights);
        let (l0b_min, l0b_max) = range(&net.l0_biases);
        println!("L0 weight range: [{l0w_min}, {l0w_max}]");
        println!("L0 bias range: [{l0b_min}, {l0b_max}]");

        let l1_weights_flat = net.l1_weights.as_flattened().as_flattened();
        let l1_biases_flat = net.l1_biases.as_flattened();
        let (l1w_min, l1w_max) = range(l1_weights_flat);
        let (l1b_min, l1b_max) = range(l1_biases_flat);
        println!("L1 weight range: [{l1w_min}, {l1w_max}]");
        println!("L1 bias range: [{l1b_min}, {l1b_max}]");

        let l2_weights_flat = net.l2_weights.as_flattened().as_flattened();
        let l2_biases_flat = net.l2_biases.as_flattened();
        let (l2w_min, l2w_max) = range(l2_weights_flat);
        let (l2b_min, l2b_max) = range(l2_biases_flat);
        println!("L2 weight range: [{l2w_min}, {l2w_max}]");
        println!("L2 bias range: [{l2b_min}, {l2b_max}]");

        let l3_weights_flat = net.l3_weights.as_flattened().as_flattened();
        let l3_biases_flat = net.l3_biases.as_flattened();
        let (l3w_min, l3w_max) = range(l3_weights_flat);
        let (l3b_min, l3b_max) = range(l3_biases_flat);
        println!("L3 weight range: [{l3w_min}, {l3w_max}]");
        println!("L3 bias range: [{l3b_min}, {l3b_max}]");

        net
    }

    fn zeroed() -> Box<Self> {
        // SAFETY: UnquantisedNetwork can be zeroed.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    fn read(reader: &mut impl std::io::Read) -> anyhow::Result<Box<Self>> {
        // SAFETY: NNUEParams can be zeroed.
        unsafe {
            let mut net = Self::zeroed();
            let mem = std::slice::from_raw_parts_mut(
                std::ptr::from_mut(net.as_mut()).cast::<u8>(),
                size_of::<Self>(),
            );
            reader.read_exact(mem)?;
            Ok(net)
        }
    }
}

impl MergedNetwork {
    fn zeroed() -> Box<Self> {
        // SAFETY: NNUEParams can be zeroed.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    fn write_bullet(&self, writer: &mut impl std::io::Write) -> anyhow::Result<()> {
        macro_rules! dump_layer {
            ($name:expr, $field:expr) => {
                writeln!(writer, $name)?;
                let len = size_of_val(&$field) / size_of::<f32>();
                // SAFETY: the field is a contiguous array of f32, so casting
                // to *const f32 is valid, and `len` is size_of_val / size_of::<f32>().
                let slice = unsafe {
                    let ptr = $field.as_ptr().cast::<f32>();
                    std::slice::from_raw_parts(ptr, len)
                };
                writer.write_all(&usize::to_le_bytes(len))?;
                for val in slice {
                    writer.write_all(&val.to_le_bytes())?;
                }
            };
        }

        dump_layer!("l0w", self.l0_weights);
        dump_layer!("l0b", self.l0_biases);
        dump_layer!("l1w", self.l1_weights);
        dump_layer!("l1b", self.l1_biases);
        dump_layer!("l2w", self.l2_weights);
        dump_layer!("l2b", self.l2_biases);
        dump_layer!("l3w", self.l3_weights);
        dump_layer!("l3b", self.l3_biases);

        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::assertions_on_constants)]
    fn quantise(&self) -> Box<QuantisedNetwork> {
        const QA_BOUND: f32 = 1.98 * QA as f32;
        const QB_BOUND: f32 = 1.98 * QB as f32;

        let mut net = QuantisedNetwork::zeroed();
        // quantise the feature transformer weights.
        let buckets = self.l0_weights.chunks_exact_const::<{ 12 * 64 * L0_OUT }>();
        let target_buckets = net
            .l0_weights
            .chunks_exact_const_mut::<{ PSQT_FEATURES * L0_OUT }>();

        for (bucket_idx, (src_bucket, tgt_bucket)) in buckets.iter().zip(target_buckets).enumerate()
        {
            // for repermuting the weights.
            let mut things_written = 0;
            for piece in Piece::all() {
                for sq in Square::all() {
                    // don't write black king data into the white king's slots
                    let in_bucket = BUCKET_MAP[sq] == bucket_idx;
                    if MERGE_KING_PLANES && in_bucket && piece == Piece::BK {
                        continue;
                    }
                    // don't write white king data into the black king's slots
                    if MERGE_KING_PLANES && !in_bucket && piece == Piece::WK {
                        continue;
                    }
                    let i = feature::psqt_index_full(
                        Colour::White,
                        Square::A1,
                        PsqtFeatureUpdate { sq, piece },
                    );
                    let j = feature::psqt_index(
                        Colour::White,
                        Square::A1,
                        PsqtFeatureUpdate { sq, piece },
                    )
                    .index();
                    assert!(
                        MERGE_KING_PLANES || i == j,
                        "if not merging the king planes, indices should match"
                    );
                    let src = &src_bucket[i * L0_OUT..i * L0_OUT + L0_OUT];
                    let tgt = &mut tgt_bucket[j * L0_OUT..j * L0_OUT + L0_OUT];
                    for (src, tgt) in src.iter().zip(tgt) {
                        // extra clamp in case bucket + factoriser goes out of the clipping bounds
                        let scaled = f32::clamp(*src, -1.98, 1.98) * f32::from(QA);
                        *tgt = scaled.round() as i16;
                    }
                    things_written += 1;
                }
            }
            assert_eq!(PSQT_FEATURES, things_written);
        }

        // transfer the threat + pawn pair weights:
        for (src, tgt) in self.l0_aux.iter().zip(net.l0_aux.iter_mut()) {
            let scaled = *src * f32::from(QA);
            if scaled.abs() > QA_BOUND {
                eprintln!("threat / pawn pair weight {scaled} is too large (max = {QA_BOUND})");
            }
            // directly hard-quantised to i8.
            *tgt = scaled.clamp(f32::from(i8::MIN), f32::from(i8::MAX)).round() as i8;
        }

        // transfer the pawngram weights:
        for (src, tgt) in self.l0_pawngram.iter().zip(net.l0_pawngram.iter_mut()) {
            let scaled = *src * f32::from(QA);
            if scaled.abs() > QA_BOUND {
                eprintln!("pawngram weight {scaled} is too large (max = {QA_BOUND})");
            }
            // // directly hard-quantised to i8.
            // *tgt = scaled.clamp(f32::from(i8::MIN), f32::from(i8::MAX)).round() as i8;
            *tgt = scaled.clamp(-QA_BOUND, QA_BOUND).round() as i16;
        }

        // quantise the FT biases
        for (src, tgt) in self.l0_biases.iter().zip(net.l0_biases.iter_mut()) {
            let scaled = *src * f32::from(QA);
            if scaled.abs() > QA_BOUND {
                eprintln!("feature transformer bias {scaled} is too large (max = {QA_BOUND})");
            }
            *tgt = scaled.clamp(-QA_BOUND, QA_BOUND).round() as i16;
        }

        // quantise the l1 weights
        for i in 0..L1_IN {
            for bucket in 0..OUTPUT_BUCKETS {
                for j in 0..L1_OUT {
                    let v = self.l1_weights[i][bucket][j] * f32::from(QB);
                    if v.abs() > QB_BOUND {
                        eprintln!("L1 weight {v} is too large (max = {QB_BOUND})");
                    }
                    let v = v.clamp(-QB_BOUND, QB_BOUND).round() as i8;
                    net.l1_weights[i][bucket][j] = v;
                }
            }
        }

        // transfer the f32 components of the network
        net.l1_biases = self.l1_biases;
        net.l2_weights = self.l2_weights;
        net.l2_biases = self.l2_biases;
        net.l3_weights = self.l3_weights;
        net.l3_biases = self.l3_biases;

        net
    }
}

impl QuantisedNetwork {
    /// Convert the network parameters into a format optimal for inference.
    #[allow(
        clippy::cognitive_complexity,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn permute(&self, use_simd: bool) -> Box<NNUEParams> {
        let mut net = NNUEParams::zeroed();
        // permute the feature transformer weights
        let src_buckets = self
            .l0_weights
            .chunks_exact_const::<{ PSQT_FEATURES * L0_OUT }>();
        let tgt_buckets = net
            .l0_weights
            .chunks_exact_const_mut::<{ PSQT_FEATURES * L0_OUT }>();
        for (src_bucket, tgt_bucket) in src_buckets.iter().zip(tgt_buckets) {
            repermute_l0_psqt_bucket(tgt_bucket, src_bucket);
        }

        // permute the feature transformer biases
        repermute_l0_bias(&mut net.l0_biases, &self.l0_biases);

        // repermute the threat / pawn pair weights
        repermute_l0_aux(&mut net.l0_aux, &self.l0_aux);

        // repermute the pawngram weights
        repermute_l0_pawngram(&mut net.l0_pawngram, &self.l0_pawngram);

        // transpose FT weights and biases so that packus transposes it back to the intended order
        if use_simd {
            type PermChunk<I> = [I; 8];
            // reinterpret as data of size __m128i
            let mut weights: Vec<&mut PermChunk<i16>> = net
                .l0_weights
                .chunks_exact_const_mut::<8>()
                .iter_mut()
                .collect();
            let mut biases: Vec<&mut PermChunk<i16>> = net
                .l0_biases
                .chunks_exact_const_mut::<8>()
                .iter_mut()
                .collect();
            let num_chunks = size_of::<PermChunk<i16>>() / size_of::<i16>();

            let num_regs = PACK_REGS;
            let order = PACK_ORDER;

            let mut regs = vec![[0i16; 8]; num_regs];

            // transpose weights
            for row in 0..PSQT_FEATURES * BUCKETS {
                let base = row * L0_OUT / num_chunks;
                for i in (0..L1_IN / num_chunks).step_by(num_regs) {
                    for j in 0..num_regs {
                        regs[j] = *weights[base + i + j];
                    }

                    for j in 0..num_regs {
                        *weights[base + i + j] = regs[order[j]];
                    }
                }
            }

            // transpose biases
            for i in (0..L1_IN / num_chunks).step_by(num_regs) {
                for j in 0..num_regs {
                    regs[j] = *biases[i + j];
                }

                for j in 0..num_regs {
                    *biases[i + j] = regs[order[j]];
                }
            }

            // now the same for the threat / pawn pair weights
            let mut i8_regs = vec![[0i8; 8]; num_regs];
            let mut threat_weights: Vec<&mut PermChunk<i8>> =
                net.l0_aux.chunks_exact_const_mut().iter_mut().collect();
            for row in 0..TIPP_FEATURES {
                let base = row * L0_OUT / num_chunks;
                for i in (0..L1_IN / num_chunks).step_by(num_regs) {
                    for j in 0..num_regs {
                        i8_regs[j] = *threat_weights[base + i + j];
                    }

                    for j in 0..num_regs {
                        *threat_weights[base + i + j] = i8_regs[order[j]];
                    }
                }
            }

            // and pawngram
            let mut i16_regs = vec![[0i16; 8]; num_regs];
            let mut pawngram_weights: Vec<&mut PermChunk<i16>> = net
                .l0_pawngram
                .chunks_exact_const_mut()
                .iter_mut()
                .collect();
            for row in 0..PAWNGRAM_FEATURES {
                let base = row * L0_OUT / num_chunks;
                for i in (0..L1_IN / num_chunks).step_by(num_regs) {
                    for j in 0..num_regs {
                        i16_regs[j] = *pawngram_weights[base + i + j];
                    }

                    for j in 0..num_regs {
                        *pawngram_weights[base + i + j] = i16_regs[order[j]];
                    }
                }
            }
        }

        // transpose the L{1,2,3} weights and biases
        let mut sorted = vec![[[0i8; L1_OUT]; OUTPUT_BUCKETS]; L1_IN];
        repermute_l1_weights(sorted.as_mut_array().unwrap(), &self.l1_weights);
        for bucket in 0..OUTPUT_BUCKETS {
            // quant the L1 weights
            if use_simd {
                for i in 0..L1_IN / L1_CHUNK_PER_32 {
                    for j in 0..L1_OUT {
                        for k in 0..L1_CHUNK_PER_32 {
                            net.l1_weights[bucket]
                                [i * L1_CHUNK_PER_32 * L1_OUT + j * L1_CHUNK_PER_32 + k] =
                                sorted[i * L1_CHUNK_PER_32 + k][bucket][j];
                        }
                    }
                }
            } else {
                for i in 0..L1_IN {
                    for j in 0..L1_OUT {
                        net.l1_weights[bucket][j * L1_IN + i] = sorted[i][bucket][j];
                    }
                }
            }

            // transfer the L1 biases
            for i in 0..L1_OUT {
                net.l1_bias[bucket][i] = self.l1_biases[bucket][i];
            }

            // transpose the L2 weights
            for i in 0..L2_IN {
                for j in 0..L2_OUT * 2 {
                    net.l2_weights[bucket][i * L2_OUT * 2 + j] = self.l2_weights[i][bucket][j];
                }
            }

            // transfer the L2 biases
            for i in 0..L2_OUT * 2 {
                net.l2_bias[bucket][i] = self.l2_biases[bucket][i];
            }

            // transfer the L3 weights
            for i in 0..L3_IN {
                for head in 0..HEADS {
                    net.l3_weights[bucket][head][i] = self.l3_weights[i][bucket][head];
                }
            }

            // transfer the L3 biases
            net.l3_bias[bucket] = self.l3_biases[bucket];
        }

        net
    }

    fn zeroed() -> Box<Self> {
        // SAFETY: NNUEParams can be zeroed.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }

    fn write(&self, writer: &mut impl std::io::Write) -> anyhow::Result<()> {
        let ptr = std::ptr::from_ref::<Self>(self).cast::<u8>();
        let len = size_of::<Self>();
        // SAFETY: We're writing a slice of bytes, and we know that the slice is valid.
        writer.write_all(unsafe { std::slice::from_raw_parts(ptr, len) })?;
        Ok(())
    }
}

fn repermute_l1_weights(
    sorted: &mut [[[i8; L1_OUT]; OUTPUT_BUCKETS]; L1_IN],
    l1_weights: &[[[i8; L1_OUT]; OUTPUT_BUCKETS]; L1_IN],
) {
    for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
        sorted[tgt_index] = l1_weights[src_index];
    }
    for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
        sorted[tgt_index + L1_IN / 2] = l1_weights[src_index + L1_IN / 2];
    }
}

fn repermute_l0_bias(feature_bias: &mut [i16; L0_OUT], unsorted: &[i16; L0_OUT]) {
    for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
        feature_bias[tgt_index] = unsorted[src_index];
    }
    for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
        feature_bias[tgt_index + L1_IN / 2] = unsorted[src_index + L1_IN / 2];
    }
}

fn repermute_l0_psqt_bucket(
    tgt_bucket: &mut [i16; PSQT_FEATURES * L0_OUT],
    unsorted: &[i16; PSQT_FEATURES * L0_OUT],
) {
    // for each input feature,
    for i in 0..PSQT_FEATURES {
        let feature = i * L0_OUT;
        // for each neuron in the layer,
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            // get the neuron's corresponding weight in the unsorted bucket,
            // and write it to the same feature (but the new position) in the target bucket.
            tgt_bucket[feature + tgt_index] = unsorted[feature + src_index];
        }
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            let tgt_index = tgt_index + L1_IN / 2;
            let src_index = src_index + L1_IN / 2;
            // get the neuron's corresponding weight in the unsorted bucket,
            // and write it to the same feature (but the new position) in the target bucket.
            tgt_bucket[feature + tgt_index] = unsorted[feature + src_index];
        }
    }
}

fn repermute_l0_aux(
    tgt: &mut Align<[i8; TIPP_FEATURES * L0_OUT]>,
    unsorted: &[i8; TIPP_FEATURES * L0_OUT],
) {
    for i in 0..TIPP_FEATURES {
        let feature = i * L0_OUT;
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            tgt[feature + tgt_index] = unsorted[feature + src_index];
        }
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            let tgt_index = tgt_index + L1_IN / 2;
            let src_index = src_index + L1_IN / 2;
            tgt[feature + tgt_index] = unsorted[feature + src_index];
        }
    }
}

fn repermute_l0_pawngram(
    tgt: &mut Align<[i16; PAWNGRAM_FEATURES * L0_OUT]>,
    unsorted: &[i16; PAWNGRAM_FEATURES * L0_OUT],
) {
    for i in 0..PAWNGRAM_FEATURES {
        let feature = i * L0_OUT;
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            tgt[feature + tgt_index] = unsorted[feature + src_index];
        }
        for (tgt_index, src_index) in REPERMUTE_INDICES.iter().copied().enumerate() {
            let tgt_index = tgt_index + L1_IN / 2;
            let src_index = src_index + L1_IN / 2;
            tgt[feature + tgt_index] = unsorted[feature + src_index];
        }
    }
}

impl NNUEParams {
    /// Size of the mapped network, padded to 2MB.
    const WEIGHT_FILE_LEN: usize = size_of::<Self>().next_multiple_of(2 * MEGABYTE);

    #[allow(clippy::too_many_lines)]
    pub fn decompress_and_alloc() -> anyhow::Result<&'static Self> {
        // this function is not particularly happy about running in parallel.
        static LOCK: Mutex<()> = Mutex::new(());
        // additionally, we'd quite like to cache the results of this function.
        static CACHED: OnceLock<Mmap> = OnceLock::new();

        // If we’re under MIRI, this function is way too slow.
        if cfg!(miri) {
            static MIRI_NULL_NETWORK: LazyLock<Box<NNUEParams>> = LazyLock::new(|| {
                // Safety: All bitpatterns of Self are valid.
                unsafe { Box::new_zeroed().assume_init() }
            });
            return Ok(&*MIRI_NULL_NETWORK);
        }

        if EMBEDDED_NNUE_VERBATIM {
            // if we're using the verbatim network, we don't need to decompress anything.
            // just return a reference to the static network.
            // SAFETY: The static network is valid for the lifetime of the program,
            // and is the same size as the NNUEParams struct.
            #[allow(clippy::cast_ptr_alignment)]
            unsafe {
                let ptr = EMBEDDED_NNUE.as_ptr();
                assert_eq!(
                    size_of::<Self>(),
                    EMBEDDED_NNUE.len(),
                    "Verbatim NNUE is not the right size, expected {} bytes, got {} bytes",
                    size_of::<Self>(),
                    EMBEDDED_NNUE.len()
                );
                assert_eq!(
                    ptr.align_offset(64),
                    0,
                    "Embedded NNUE is not aligned to 64 bytes, ptr is {ptr:p}"
                );
                // SAFETY: We know that the pointer is valid and aligned.
                return Ok(&*ptr.cast::<Self>());
            }
        }

        let _guard = LOCK.lock().unwrap();
        // check if we've already loaded the weights
        if let Some(cached) = CACHED.get() {
            // cast the mmap to a NNUEParams
            // SAFETY: We check that the mmap is the right size and alignment.
            #[allow(clippy::cast_ptr_alignment)]
            let params: &'static Self = unsafe { &*cached.as_ptr().cast::<Self>() };

            return Ok(params);
        }

        let weights_file_name = format!(
            "viridithas-shared-network-weights-v2-{}-{}-{}-{:X}.bin",
            std::env::consts::ARCH,
            std::env::consts::OS,
            // target cpu
            nnue::simd::ARCH,
            // avoid clashing with other versions
            nnue_checksum(),
        );

        let temp_dir = std::env::temp_dir();
        let weights_path = temp_dir.join(&weights_file_name);

        // Try to open existing weights file
        let exists = weights_path
            .try_exists()
            .with_context(|| format!("Could not check existence of {}", weights_path.display()))?;

        if exists {
            let mmap = Self::map_weight_file(&weights_path).with_context(|| {
                format!(
                    "Failed while attempting to load pre-existing weight file at {}",
                    weights_path.display()
                )
            })?;

            // store the mmap in the cache
            CACHED.set(mmap).unwrap();

            // cast the mmap to a NNUEParams
            // SAFETY: We check that the mmap is the right size and alignment.
            #[allow(clippy::cast_ptr_alignment)]
            let params: &'static Self = unsafe { &*CACHED.get().unwrap().as_ptr().cast::<Self>() };

            return Ok(params);
        }

        let mut net = QuantisedNetwork::zeroed();
        // SAFETY: QN is POD and we only write to it.
        let mut mem = unsafe {
            std::slice::from_raw_parts_mut(
                std::ptr::from_mut(net.as_mut()).cast::<u8>(),
                size_of::<QuantisedNetwork>(),
            )
        };
        let expected_bytes = mem.len() as u64;
        let decoding_start = std::time::Instant::now();
        let mut decoder = StreamingDecoder::new(EMBEDDED_NNUE)
            .with_context(|| "Failed to construct zstd decoder for NNUE weights.")?;
        let bytes_written = std::io::copy(&mut decoder, &mut mem)
            .with_context(|| "Failed to decompress NNUE weights.")?;
        let decoding_time = decoding_start.elapsed();
        println!(
            "info string decompressed NNUE weights in {}us",
            decoding_time.as_micros()
        );
        anyhow::ensure!(
            bytes_written == expected_bytes,
            "encountered issue while decompressing NNUE weights, expected {expected_bytes} bytes, but got {bytes_written}"
        );
        let use_simd = cfg!(any(target_arch = "x86_64", target_feature = "neon"));
        let net = net.permute(use_simd);

        // create a temporary file to store the weights
        // uses a path unique to our process to avoid
        // a race condition where one process is quicker at
        // writing the file than another.
        let temp_path = weights_path.with_extension(format!("tmp.{}", std::process::id()));

        // If we get here, we need to create and populate the weights file
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            // use a temporary path to avoid race conditions
            .open(&temp_path)
            .with_context(|| format!("Failed to open temporary file at {}", temp_path.display()))?;

        // Allocate the file to the right size
        file.set_len(Self::WEIGHT_FILE_LEN as u64)
            .with_context(|| {
                format!(
                    "Failed to set length of file at {} to {}",
                    temp_path.display(),
                    Self::WEIGHT_FILE_LEN,
                )
            })?;

        // SAFETY: This file must not be modified while we have a reference to it.
        // we avoid doing this ourselves, but we can't defend against other processes.
        let mut mmap = unsafe {
            memmap2::MmapOptions::new()
                .map_mut(&file)
                .with_context(|| format!("Failed to map temp file at {}", temp_path.display()))?
        };

        #[cfg(target_os = "linux")]
        let _ = mmap.advise(memmap2::Advice::HugePage);

        // Verify that the pointer is aligned to 64 bytes
        anyhow::ensure!(
            mmap.as_ptr().align_offset(64) == 0,
            "Temporary file mmap pointer is not aligned to 64 bytes"
        );

        // write the NNUEParams to the mmap
        #[allow(clippy::cast_ptr_alignment)]
        let ptr = mmap.as_mut_ptr().cast::<Self>();
        // SAFETY: We just allocated the mmap, and we know that the pointer is aligned to 64 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(net.as_ref(), ptr, 1);
        }

        // sync the file to disk
        mmap.flush().with_context(|| {
            format!(
                "Failed to flush mmaped temporary file at {}",
                temp_path.display()
            )
        })?;

        // move the file to the correct path
        let rename_result = std::fs::rename(&temp_path, &weights_path);

        // if the file now exists, either we succeeded or got beaten to the punch:
        let exists = weights_path
            .try_exists()
            .with_context(|| format!("Could not check existence of {}", weights_path.display()))?;

        if !exists {
            let tfile = temp_path.file_name().unwrap_or_else(|| "<empty>".as_ref());
            let wfile = weights_path
                .file_name()
                .unwrap_or_else(|| "<empty>".as_ref());

            rename_result.with_context(|| {
                format!(
                    "Failed to rename temp file from {} to {} in {}",
                    tfile.display(),
                    wfile.display(),
                    temp_dir.display()
                )
            })?;

            panic!("Somehow rename succeeded but the file doesn't exist!");
        }

        #[cfg(debug_assertions)]
        {
            // log that we've created the file freshly
            println!(
                "Created NNUE weights file at {} from decompressed data",
                weights_path.display()
            );
        }

        // file created, return the mapped weights
        let mmap = Self::map_weight_file(&weights_path).with_context(|| {
            format!(
                "Failed while attempting to load just-created weight file at {}",
                weights_path.display()
            )
        })?;

        // store the mmap in the cache
        CACHED.set(mmap).unwrap();

        // cast the mmap to a NNUEParams
        // SAFETY: We check that the mmap is the right size and alignment.
        #[allow(clippy::cast_ptr_alignment)]
        let params: &'static Self = unsafe { &*CACHED.get().unwrap().as_ptr().cast::<Self>() };

        Ok(params)
    }

    fn map_weight_file(weights_path: &Path) -> anyhow::Result<Mmap> {
        let without_full_ext = weights_path.with_extension("tmp");
        let without_full_ext = without_full_ext.as_os_str().to_string_lossy();

        // wait until there are no temporary files left
        //
        // this is a bit of a hack, but it's the best way to ensure that the file is
        // fully written before we try to use it.
        let temp_dir_path = weights_path.parent().with_context(|| {
            format!(
                "Weights path ({}) is not in a directory!",
                weights_path.display()
            )
        })?;
        while std::fs::read_dir(temp_dir_path)
            .with_context(|| {
                format!(
                    "Failed to read temporary directory at {}",
                    temp_dir_path.display()
                )
            })?
            .filter_map(Result::ok)
            .any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(&*without_full_ext)
            })
        {
            std::thread::sleep(Duration::from_millis(100));
        }

        let file = File::open(weights_path).with_context(|| {
            format!("Failed to open weights file at {}", weights_path.display())
        })?;
        // SAFETY: This file must not be modified while we have a reference to it.
        // we avoid doing this ourselves, but we can't defend against other processes.
        let mmap = unsafe {
            memmap2::MmapOptions::new().map(&file).with_context(|| {
                format!("Failed to map weights file at {}", weights_path.display())
            })?
        };

        #[cfg(target_os = "linux")]
        {
            // https://man7.org/linux/man-pages/man2/madvise.2.html
            // MADV_COLLAPSE (since Linux 6.1)
            // > Perform a best-effort synchronous collapse of the native
            // > pages mapped by the memory range into Transparent Huge
            // > Pages (THPs).  MADV_COLLAPSE operates on the current state
            // > of memory of the calling process and makes no persistent
            // > changes or guarantees on how pages will be mapped,
            // > constructed, or faulted in the future.
            const MADV_COLLAPSE: libc::c_int = 25;
            let _ = mmap.advise(memmap2::Advice::HugePage);
            // SAFETY: AIUI it is hard to misuse madvise().
            //         We pass a valid range of memory.
            unsafe { libc::madvise(mmap.as_ptr().cast_mut().cast(), mmap.len(), MADV_COLLAPSE) };
        }

        anyhow::ensure!(
            mmap.len() == Self::WEIGHT_FILE_LEN,
            "Wrong number of bytes: expected {}, got {}",
            Self::WEIGHT_FILE_LEN,
            mmap.len()
        );

        anyhow::ensure!(
            mmap.as_ptr().align_offset(64) == 0,
            "Pointer is not aligned to 64 bytes"
        );

        #[cfg(debug_assertions)]
        {
            // log the address of the mmap with pointer formatting
            println!(
                "Loaded NNUE weights from mmap at {:p} from file {}",
                mmap.as_ptr(),
                weights_path.display()
            );
        }

        Ok(mmap)
    }

    fn zeroed() -> Box<Self> {
        // SAFETY: NNUEParams can be zeroed.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        }
    }
}

pub fn quantise(input: &std::path::Path, output: &std::path::Path) -> anyhow::Result<()> {
    let input_file =
        File::open(input).with_context(|| format!("Failed to open file at {}", input.display()))?;
    let mut reader = BufReader::new(input_file);
    let mut writer = File::create(output)
        .with_context(|| format!("Failed to create file at {}", output.display()))?;
    let unquantised_net = UnquantisedNetwork::read(&mut reader)?;
    let net = unquantised_net.merge().quantise();
    net.write(&mut writer)?;
    Ok(())
}

pub fn merge(input: &std::path::Path, output: &std::path::Path) -> anyhow::Result<()> {
    let input_file =
        File::open(input).with_context(|| format!("Failed to open file at {}", input.display()))?;
    let mut reader = BufReader::new(input_file);
    let output_file = File::create(output)
        .with_context(|| format!("Failed to create file at {}", output.display()))?;
    let mut writer = BufWriter::new(output_file);
    let unquantised_net = UnquantisedNetwork::read(&mut reader)?;
    let net = unquantised_net.merge();
    net.write_bullet(&mut writer)?;
    Ok(())
}

pub fn dump_verbatim(output: &std::path::Path) -> anyhow::Result<()> {
    let output_file = File::create(output)
        .with_context(|| format!("Failed to create file at {}", output.display()))?;
    let mut writer = BufWriter::new(output_file);
    let network = NNUEParams::decompress_and_alloc()
        .with_context(|| "Failed to decompress and allocate NNUEParams")?;
    // SAFETY: look,
    let slice = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref::<NNUEParams>(network).cast::<u8>(),
            size_of::<NNUEParams>(),
        )
    };
    writer.write_all(slice)?;
    Ok(())
}

enum BoxedOrStatic<T: 'static> {
    Boxed(Box<T>),
    Static(&'static T),
}

impl<T> Deref for BoxedOrStatic<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Boxed(b) => b.as_ref(),
            Self::Static(s) => s,
        }
    }
}

pub fn dry_run() -> anyhow::Result<()> {
    use BoxedOrStatic::{Boxed, Static};
    if !EMBEDDED_NNUE_VERBATIM {
        println!("[#] Embedded NNUE is compressed, dry-run must operate on zeroed network.");
    }
    println!("[#] Constructing Board");
    let start_pos = Board::startpos();
    println!("[#] Generating network parameters");
    let nnue_params = if EMBEDDED_NNUE_VERBATIM {
        Static(NNUEParams::decompress_and_alloc()?)
    } else {
        // create a zeroed network
        Boxed(NNUEParams::zeroed())
    };
    println!("[#] Generating network state");
    let state = NNUEState::new(&start_pos, &nnue_params);
    println!("[#] Running forward pass");
    let eval = state.evaluate(&nnue_params, &start_pos);
    std::hint::black_box(eval);
    Ok(())
}

/// The size of the stack used to store the activations of the hidden layer.
const ACC_STACK_SIZE: usize = MAX_DEPTH + 1;

/// Struct representing some unmaterialised feature update made as part of a move.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PsqtFeatureUpdate {
    pub sq: Square,
    pub piece: Piece,
}

/// Struct representing some unmaterialised threat update made as part of a move.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct ThreatFeatureUpdate {
    pub attacker: Piece,
    pub from: Square,
    pub victim: Piece,
    pub to: Square,
}

impl ThreatFeatureUpdate {
    pub fn index(self, colour: Colour, king: Square) -> (bool, u32) {
        feature::threat_index(colour, king, self.attacker, self.victim, self.from, self.to)
    }
}

impl Display for PsqtFeatureUpdate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{piece} on {sq}", piece = self.piece, sq = self.sq)
    }
}

#[derive(PartialEq, Eq, Clone, Debug, Default)]
pub struct PsqtUpdateBuffer {
    add: ArrayVec<PsqtFeatureUpdate, 2>,
    sub: ArrayVec<PsqtFeatureUpdate, 2>,
}

impl PsqtUpdateBuffer {
    pub fn move_piece(&mut self, from: Square, to: Square, piece: Piece) {
        self.add.push(PsqtFeatureUpdate { sq: to, piece });
        self.sub.push(PsqtFeatureUpdate { sq: from, piece });
    }

    pub fn clear_piece(&mut self, sq: Square, piece: Piece) {
        self.sub.push(PsqtFeatureUpdate { sq, piece });
    }

    pub fn add_piece(&mut self, sq: Square, piece: Piece) {
        self.add.push(PsqtFeatureUpdate { sq, piece });
    }

    pub fn adds(&self) -> &[PsqtFeatureUpdate] {
        &self.add[..]
    }

    pub fn subs(&self) -> &[PsqtFeatureUpdate] {
        &self.sub[..]
    }

    pub fn clear(&mut self) {
        self.add.clear();
        self.sub.clear();
    }
}

#[derive(PartialEq, Eq, Clone, Debug, Default)]
pub struct AuxUpdateBuffer {
    pub add: ArrayVec<ThreatFeatureUpdate, 128>,
    pub sub: ArrayVec<ThreatFeatureUpdate, 128>,
    pub afore: [SquareSet; 2],
    pub after: [SquareSet; 2],
}

impl AuxUpdateBuffer {
    pub fn clear(&mut self) {
        self.add.clear();
        self.sub.clear();
        #[cfg(debug_assertions)]
        {
            self.afore = [SquareSet::FULL; 2];
            self.after = [SquareSet::FULL; 2];
        }
    }
}

/// Combined PSQT + threat update buffer, filled during move-making.
#[derive(PartialEq, Eq, Clone, Debug, Default)]
pub struct UpdateBuffer {
    pub psqt: PsqtUpdateBuffer,
    pub aux: AuxUpdateBuffer,
}

impl UpdateBuffer {
    pub fn clear(&mut self) {
        self.psqt.clear();
        self.aux.clear();
    }
}

/// Stores last-seen accumulators for each bucket, so that we can hopefully avoid
/// having to completely recompute the accumulator for a position, instead
/// partially reconstructing it from the last-seen accumulator.
pub struct BucketAccumulatorCache {
    // both of these are BUCKETS * 2, rather than just BUCKETS,
    // because we use a horizontally-mirrored architecture.
    accs: [[Align<[i16; ACC_LEN]>; 2]; BUCKETS * 2],
    board_states: [[PieceLayout; BUCKETS * 2]; 2],
}

impl BucketAccumulatorCache {
    #[allow(clippy::too_many_lines)]
    pub fn load_accumulator_for_position(
        &mut self,
        nnue_params: &NNUEParams,
        board_state: PieceLayout,
        colour: Colour,
        acc: &mut Accumulator,
    ) {
        let king = (board_state.pieces[PieceType::King] & board_state.colours[colour])
            .first()
            .unwrap();
        let bucket = BUCKET_MAP[king.relative_to(colour)];
        let cache_acc = &mut self.accs[bucket][colour];

        let mut adds = ArrayVec::<_, 32>::new();
        let mut subs = ArrayVec::<_, 32>::new();
        self.board_states[colour][bucket].update_iter(board_state, |sq, piece, is_add| {
            let index = feature::psqt_index(colour, king, PsqtFeatureUpdate { sq, piece });
            if is_add {
                adds.push(index);
            } else {
                subs.push(index);
            }
        });

        let matrix_rows = nnue_params
            .l0_weights
            .aligned_rows::<{ PSQT_FEATURES * L0_OUT }>();
        let weights = &matrix_rows[bucket % BUCKETS];

        accumulator::vector_update_inplace_psqt(cache_acc, weights, &adds, &subs);

        acc.halves[colour] = cache_acc.clone();

        self.board_states[colour][bucket] = board_state;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MovedPiece {
    pub from: Square,
    pub to: Square,
    pub piece: Piece,
}

trait AccUpdateType {
    const PSQT: bool;
}

struct PsqtUpdate;
impl AccUpdateType for PsqtUpdate {
    const PSQT: bool = true;
}

struct ThreatUpdate;
impl AccUpdateType for ThreatUpdate {
    const PSQT: bool = false;
}

/// State of the partial activations of the NNUE network.
#[allow(clippy::upper_case_acronyms)]
pub struct NNUEState {
    /// Board-state accumulators for the first layer.
    pub psqt_accumulators: [Accumulator; ACC_STACK_SIZE],
    /// “dirty” flags for the PSQT accumulators.
    pub psqt_correct: [[bool; 2]; ACC_STACK_SIZE],

    /// Threat-state accumulators for the first layer.
    pub threat_accumulators: [Accumulator; ACC_STACK_SIZE],
    /// “dirty” flags for the threat accumulators.
    pub threat_correct: [[bool; 2]; ACC_STACK_SIZE],

    /// Diffs for the updates.
    pub updates: [UpdateBuffer; ACC_STACK_SIZE],

    /// Moves made for update computation.
    pub moves: [MovedPiece; ACC_STACK_SIZE],
    /// Index of the current accumulator.
    pub current_acc: usize,

    /// Cache of last-seen accumulators for each bucket.
    pub bucket_cache: BucketAccumulatorCache,
}

impl NNUEState {
    /// Create a new `NNUEState`.
    pub fn new(board: &Board, nnue_params: &NNUEParams) -> Box<Self> {
        // SAFETY: NNUEState has four fields:
        // {white,black}_pov, which are just arrays of ints, for whom the all-zeroes bitpattern is valid.
        // current_acc, which is just an int, so the all-zeroes bitpattern is valid.
        // accumulators, which is an array of Accumulator<SIZE>.
        //     Accumulator is a struct containing a pair of arrays of ints, so this field is safe for zeroing too.
        // As all fields can be safely initialised to all zeroes, the following code is sound.
        let mut net: Box<Self> = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout);
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr.cast())
        };

        net.reïnit_from(board, nnue_params);

        net
    }

    /// reïnitialise the state from a board.
    pub fn reïnit_from(&mut self, board: &Board, nnue_params: &NNUEParams) {
        // set the current accumulator to the first one
        self.current_acc = 0;

        // initalise all the accumulators in the bucket cache to the bias
        for acc in &mut self.bucket_cache.accs {
            acc[Colour::White] = nnue_params.l0_biases.clone();
            acc[Colour::Black] = nnue_params.l0_biases.clone();
        }
        // initialise all the board states in the bucket cache to the empty board
        for board_state in self.bucket_cache.board_states.iter_mut().flatten() {
            *board_state = PieceLayout::default();
        }

        // refresh the first accumulator
        for colour in Colour::all() {
            // PSQT half:
            self.bucket_cache.load_accumulator_for_position(
                nnue_params,
                board.state.bbs,
                colour,
                &mut self.psqt_accumulators[0],
            );
            self.psqt_correct[0][colour] = true;

            // threat half:
            accumulator::refresh_aux(
                &nnue_params.l0_aux,
                &mut self.threat_accumulators[0].halves[colour],
                board,
                colour,
            );
            self.threat_correct[0][colour] = true;
        }
    }

    fn requires_refresh<A: AccUpdateType>(piece: Piece, from: Square, to: Square) -> bool {
        if piece.piece_type() != PieceType::King {
            return false;
        }

        // Threat features are not king-bucketed:
        if A::PSQT {
            BUCKET_MAP[from] != BUCKET_MAP[to]
        } else {
            // do we cross the mid-line?
            // [0,1,2,3,4,5,6,7] ⇒ [0,0,0,0,1,1,1,1]
            from.file() as u8 / 4 != to.file() as u8 / 4
        }
    }

    fn can_efficiently_update<A: AccUpdateType>(&self, colour: Colour) -> bool {
        let correct_table = if A::PSQT {
            &self.psqt_correct
        } else {
            &self.threat_correct
        };
        let mut curr_idx = self.current_acc;
        loop {
            curr_idx -= 1;

            let mv = self.moves[curr_idx];
            let from = mv.from.relative_to(colour);
            let to = mv.to.relative_to(colour);
            let piece = mv.piece;

            if piece.colour() == colour && Self::requires_refresh::<A>(piece, from, to) {
                return false;
            }
            if correct_table[curr_idx][colour] {
                return true;
            }
        }
    }

    fn apply_lazy_updates<A: AccUpdateType>(
        &mut self,
        nnue_params: &NNUEParams,
        board: &Board,
        colour: Colour,
    ) {
        let stack = if A::PSQT {
            &mut self.psqt_accumulators
        } else {
            &mut self.threat_accumulators
        };

        let correct = if A::PSQT {
            &mut self.psqt_correct
        } else {
            &mut self.threat_correct
        };

        let mut curr_index = self.current_acc;
        loop {
            curr_index -= 1;

            if correct[curr_index][colour] {
                break;
            }
        }

        let king = board.state.bbs.king_sq(colour);

        loop {
            let (front, back) = stack.split_at_mut(curr_index + 1);
            let src_acc = front.last().unwrap();
            let tgt_acc = back.first_mut().unwrap();

            if A::PSQT {
                Self::materialise_new_psqt_acc_from(
                    src_acc,
                    tgt_acc,
                    &self.updates[curr_index].psqt,
                    king,
                    colour,
                    nnue_params,
                );
            } else {
                Self::materialise_new_aux_acc_from(
                    src_acc,
                    tgt_acc,
                    &self.updates[curr_index].aux,
                    king,
                    colour,
                    nnue_params,
                );
            }

            correct[curr_index + 1][colour] = true;

            curr_index += 1;
            if curr_index == self.current_acc {
                break;
            }
        }
    }

    /// Apply all in-flight updates, generating all the accumulators up to the current one.
    ///
    /// When we do this, we update the piece-square and threat features separately,
    /// as threat features are almost-always updatable efficiently, as they are not
    /// bucketed (though they do mirror when the king crosses the center-line).
    pub fn force(&mut self, board: &Board, nnue_params: &NNUEParams) {
        for colour in Colour::all() {
            if !self.psqt_correct[self.current_acc][colour] {
                if self.can_efficiently_update::<PsqtUpdate>(colour) {
                    self.apply_lazy_updates::<PsqtUpdate>(nnue_params, board, colour);
                } else {
                    self.bucket_cache.load_accumulator_for_position(
                        nnue_params,
                        board.state.bbs,
                        colour,
                        &mut self.psqt_accumulators[self.current_acc],
                    );
                    self.psqt_correct[self.current_acc][colour] = true;
                }
            }

            if !self.threat_correct[self.current_acc][colour] {
                if self.can_efficiently_update::<ThreatUpdate>(colour) {
                    self.apply_lazy_updates::<ThreatUpdate>(nnue_params, board, colour);
                } else {
                    accumulator::refresh_aux(
                        &nnue_params.l0_aux,
                        &mut self.threat_accumulators[self.current_acc].halves[colour],
                        board,
                        colour,
                    );
                    self.threat_correct[self.current_acc][colour] = true;
                }
            }
        }
    }

    /// Shunt the top of the acc stack to the bottom.
    #[cfg(feature = "datagen")]
    pub fn collapse_stack(&mut self) {
        assert_eq!(self.psqt_correct[self.current_acc], [true; 2]);
        assert_eq!(self.threat_correct[self.current_acc], [true; 2]);

        if self.current_acc == 0 {
            return;
        }

        let (bottom, top) = self.psqt_accumulators.split_at_mut(self.current_acc);
        bottom[0].halves.clone_from(&top[0].halves);
        let (bottom, top) = self.threat_accumulators.split_at_mut(self.current_acc);
        bottom[0].halves.clone_from(&top[0].halves);
        self.psqt_correct[0] = [true; 2];
        self.threat_correct[0] = [true; 2];
        self.current_acc = 0;
    }

    pub fn hint_common_access(&mut self, pos: &Board, nnue_params: &NNUEParams) {
        self.hint_common_access_for_perspective::<White>(pos, nnue_params);
        self.hint_common_access_for_perspective::<Black>(pos, nnue_params);
    }

    fn hint_common_access_for_perspective<C: Col>(
        &mut self,
        pos: &Board,
        nnue_params: &NNUEParams,
    ) {
        if self.psqt_correct[self.current_acc][C::COLOUR] {
            return;
        }

        let oldest = self.try_find_computed_accumulator::<C>(pos);

        if let Some(source) = oldest {
            assert!(self.psqt_correct[source][C::COLOUR]);
            // directly construct the top accumulator from the last-known-good one
            let mut curr_index = source;
            let king = pos.state.bbs.king_sq(C::COLOUR);
            let bucket = BUCKET_MAP[king.relative_to(C::COLOUR)];
            let matrix_rows = nnue_params
                .l0_weights
                .aligned_rows::<{ PSQT_FEATURES * L0_OUT }>();
            let weights = &matrix_rows[bucket % BUCKETS];

            let mut adds = ArrayVec::<_, 32>::new();
            let mut subs = ArrayVec::<_, 32>::new();

            loop {
                for &add in self.updates[curr_index].psqt.adds() {
                    adds.push(feature::psqt_index(C::COLOUR, king, add));
                }
                for &sub in self.updates[curr_index].psqt.subs() {
                    subs.push(feature::psqt_index(C::COLOUR, king, sub));
                }

                curr_index += 1;

                if curr_index == self.current_acc {
                    break;
                }
            }

            self.psqt_accumulators[self.current_acc].halves[C::COLOUR] =
                self.psqt_accumulators[source].halves[C::COLOUR].clone();
            accumulator::vector_update_inplace_psqt(
                &mut self.psqt_accumulators[self.current_acc].halves[C::COLOUR],
                weights,
                &adds,
                &subs,
            );
        } else {
            self.bucket_cache.load_accumulator_for_position(
                nnue_params,
                pos.state.bbs,
                C::COLOUR,
                &mut self.psqt_accumulators[self.current_acc],
            );
        }

        self.psqt_correct[self.current_acc][C::COLOUR] = true;
    }

    /// Find the index of the first materialised accumulator, or nothing
    /// if moving back that far would be too costly.
    #[allow(
        clippy::cast_sign_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap
    )]
    fn try_find_computed_accumulator<C: Col>(&self, pos: &Board) -> Option<usize> {
        let mut idx = self.current_acc;
        let mut budget = pos.state.bbs.occupied().count() as i32;
        while idx > 0 && !self.psqt_correct[idx][C::COLOUR] {
            let mv = self.moves[idx - 1];
            let psqt_updates = &self.updates[idx - 1].psqt;
            if mv.piece.colour() == C::COLOUR
                // wrote PsqtUpdate to fix lint, as-yet unsure of correctness
                && Self::requires_refresh::<PsqtUpdate>(
                    mv.piece,
                    mv.from.relative_to(C::COLOUR),
                    mv.to.relative_to(C::COLOUR),
                )
            {
                break;
            }
            let adds = psqt_updates.adds().len() as i32;
            let subs = psqt_updates.subs().len() as i32;
            budget -= adds + subs + 1;
            if budget < 0 {
                break;
            }
            idx -= 1;
        }
        if self.psqt_correct[idx][C::COLOUR] {
            Some(idx)
        } else {
            None
        }
    }

    pub fn materialise_new_psqt_acc_from(
        src_acc: &Accumulator,
        tgt_acc: &mut Accumulator,
        updates: &PsqtUpdateBuffer,
        king: Square,
        colour: Colour,
        nnue_params: &NNUEParams,
    ) {
        let bucket = BUCKET_MAP[king.relative_to(colour)];

        let matrix_rows = nnue_params
            .l0_weights
            .aligned_rows::<{ PSQT_FEATURES * L0_OUT }>();
        let bucket = &matrix_rows[bucket % BUCKETS];

        let src = &src_acc.halves[colour];
        let tgt = &mut tgt_acc.halves[colour];

        match (updates.adds(), updates.subs()) {
            // quiet or promotion
            (&[add], &[sub]) => {
                let add = feature::psqt_index(colour, king, add);
                let sub = feature::psqt_index(colour, king, sub);
                accumulator::vector_add_sub_psqt(src, tgt, bucket, add, sub);
            }
            // capture
            (&[add], &[sub1, sub2]) => {
                let add = feature::psqt_index(colour, king, add);
                let sub1 = feature::psqt_index(colour, king, sub1);
                let sub2 = feature::psqt_index(colour, king, sub2);
                accumulator::vector_add_sub2_psqt(src, tgt, bucket, add, sub1, sub2);
            }
            // castling
            (&[add1, add2], &[sub1, sub2]) => {
                let add1 = feature::psqt_index(colour, king, add1);
                let add2 = feature::psqt_index(colour, king, add2);
                let sub1 = feature::psqt_index(colour, king, sub1);
                let sub2 = feature::psqt_index(colour, king, sub2);
                accumulator::vector_add2_sub2_psqt(src, tgt, bucket, add1, add2, sub1, sub2);
            }
            (_, _) => panic!("invalid update buffer: {updates:?}"),
        }
    }

    pub fn materialise_new_aux_acc_from(
        src_acc: &Accumulator,
        tgt_acc: &mut Accumulator,
        updates: &AuxUpdateBuffer,
        king: Square,
        colour: Colour,
        nnue_params: &NNUEParams,
    ) {
        let src = &src_acc.halves[colour];
        let tgt = &mut tgt_acc.halves[colour];

        accumulator::vector_update_aux(src, tgt, &nnue_params.l0_aux, updates, king, colour);
    }

    /// Evaluate the final layer on the partial activations.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn evaluate(&self, nn: &NNUEParams, board: &Board) -> i32 {
        use crate::chess::types::File;

        const K: f32 = SCALE as f32;

        debug_assert!(
            self.psqt_correct[self.current_acc][0] && self.psqt_correct[self.current_acc][1]
        );

        debug_assert!(
            self.threat_correct[self.current_acc][0] && self.threat_correct[self.current_acc][1]
        );

        let stm = board.turn();
        let ntm = !stm;
        let out = output_bucket(board);

        let psqt_acc = &self.psqt_accumulators[self.current_acc];
        let thrt_acc = &self.threat_accumulators[self.current_acc];

        let [stm_psqt, ntm_psqt] = if stm == Colour::White {
            psqt_acc.halves.each_ref()
        } else {
            [
                &psqt_acc.halves[Colour::Black],
                &psqt_acc.halves[Colour::White],
            ]
        };
        let [stm_thrt, ntm_thrt] = if stm == Colour::White {
            thrt_acc.halves.each_ref()
        } else {
            [
                &thrt_acc.halves[Colour::Black],
                &thrt_acc.halves[Colour::White],
            ]
        };

        let stm_gram_index = board.state.keys.pawn[stm]
            [usize::from(board.state.bbs.king_sq(stm).file() >= File::E)]
            % PAWNGRAM_FEATURES as u64;
        let ntm_gram_index = board.state.keys.pawn[ntm]
            [usize::from(board.state.bbs.king_sq(ntm).file() >= File::E)]
            % PAWNGRAM_FEATURES as u64;
        let pawngram = nn.l0_pawngram.aligned_rows::<L0_OUT>();
        let stm_gram = &pawngram[stm_gram_index as usize];
        let ntm_gram = &pawngram[ntm_gram_index as usize];

        let mut l2_inputs = Align([0.0; L2_IN]);
        let mut l3_inputs = Align([0.0; L3_IN]);

        layers::activate_ft_and_propagate_l1(
            stm_psqt,
            ntm_psqt,
            stm_thrt,
            ntm_thrt,
            stm_gram,
            ntm_gram,
            &nn.l1_weights[out],
            &nn.l1_bias[out],
            &mut l2_inputs,
        );
        layers::propagate_l2(
            &l2_inputs,
            &nn.l2_weights[out],
            &nn.l2_bias[out],
            &mut l3_inputs,
        );

        if HEADS == 1 {
            let mut l3_output = 0.0;

            layers::propagate_l3(
                &l3_inputs,
                &nn.l3_weights[out][0],
                nn.l3_bias[out][0],
                &mut l3_output,
            );

            (l3_output * SCALE as f32) as i32
        } else if HEADS == 3 {
            let mut l3_output_logits = [0.0; 3];

            for ((w, b), o) in nn.l3_weights[out]
                .iter()
                .zip(nn.l3_bias[out])
                .zip(&mut l3_output_logits)
            {
                layers::propagate_l3(&l3_inputs, w, b, o);
            }

            // softmax
            let mut win = l3_output_logits[2];
            let mut draw = l3_output_logits[1];
            let mut loss = l3_output_logits[0];

            let max = win.max(draw).max(loss);

            win = (win - max).exp();
            draw = (draw - max).exp();
            loss = (loss - max).exp();

            let sum = win + draw + loss;

            win /= sum;
            draw /= sum;
            // loss /= sum;

            let score = draw.mul_add(0.5, win).clamp(0.0, 1.0);

            (-K * (1.0 / score - 1.0).ln()) as i32
        } else {
            panic!("Unsupported number of heads: {HEADS}");
        }
    }
}

/// Benchmark the inference portion of the NNUE evaluation.
/// (everything after the feature extraction)
pub fn inference_benchmark(state: &NNUEState, nnue_params: &NNUEParams) {
    let start = std::time::Instant::now();
    let board = Board::startpos();
    for _ in 0..1_000_000 {
        std::hint::black_box(std::hint::black_box(state).evaluate(
            std::hint::black_box(nnue_params),
            std::hint::black_box(&board),
        ));
    }
    let elapsed = start.elapsed();
    let nanos = elapsed.as_nanos();
    let ns_per_eval = nanos / 1_000_000;
    println!("{ns_per_eval} ns per evaluation");
}

pub fn visualise_nnue() -> anyhow::Result<()> {
    let nnue_params = NNUEParams::decompress_and_alloc()?;
    // create folder for the images
    let path = std::path::PathBuf::from("nnue-visualisations");
    std::fs::create_dir_all(&path)
        .with_context(|| "Failed to create NNUE visualisations folder.")?;
    for neuron in 0..L0_OUT {
        nnue_params.visualise_neuron(neuron, &path);
    }
    nnue_params.composite_neurons(&path);
    let (min, max) = nnue_params.min_max_feature_weight();
    println!("Min / Max FT values: {min} / {max}");
    Ok(())
}

const IMAGE_SPACING: usize = 0;

impl NNUEParams {
    pub fn visualise_neuron(&self, neuron: usize, path: &std::path::Path) {
        let image = self.neuron_image(neuron);
        let path = path.join(format!("neuron_{neuron}.tga"));
        image.save_as_tga(path);
    }

    fn neuron_image(&self, neuron: usize) -> Image {
        #![allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        // remap pieces to keep opposite colours together
        static PIECE_REMAPPING: [usize; 12] = [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11];
        assert!(neuron < L0_OUT);
        let starting_idx = neuron;
        let mut slice = Vec::with_capacity(768);
        for colour in Colour::all() {
            for piece_type in PieceType::all() {
                for square in Square::all() {
                    let white_king = Square::H1;
                    let f = PsqtFeatureUpdate {
                        sq: square,
                        piece: Piece::new(colour, piece_type),
                    };
                    let feature_index = feature::psqt_index(Colour::White, white_king, f);
                    let index = feature_index.index() * L0_OUT + starting_idx;
                    slice.push(self.l0_weights[index]);
                }
            }
        }

        let max_abs = slice.iter().copied().map(i16::unsigned_abs).max().unwrap();
        let weight_to_colour = |weight: i16| -> u32 {
            if max_abs == 0 {
                return image::inferno_colour_map(0);
            }
            let magnitude = f32::from(weight.unsigned_abs()) / f32::from(max_abs);
            let idx = (magnitude * 255.0).round() as u8;
            if weight >= 0 {
                image::inferno_colour_map(idx)
            } else {
                image::cool_inferno_colour_map(idx)
            }
        };

        let mut image = Image::zeroed(8 * 6 + IMAGE_SPACING * 5, 8 * 2 + IMAGE_SPACING);

        for (piece, chunk) in slice.chunks(64).enumerate() {
            let piece = PIECE_REMAPPING[piece];
            let piece_colour = piece % 2;
            let piece_type = piece / 2;
            for (square, &weight) in chunk.iter().enumerate() {
                let row = square / 8;
                let col = square % 8;
                let colour = if (row == 0 || row == 7) && piece_type == 0 {
                    0 // pawns on first and last rank are always 0
                } else {
                    weight_to_colour(weight)
                };
                image.set(
                    col + piece_type * (8 + IMAGE_SPACING),
                    row + piece_colour * (8 + IMAGE_SPACING),
                    colour,
                );
            }
        }

        image
    }

    pub fn composite_neurons(&self, path: &Path) {
        const TILE_W: usize = 8 * 6 + IMAGE_SPACING * 5;
        const TILE_H: usize = 8 * 2 + IMAGE_SPACING;

        // aiming for a 16:9 aspect ratio
        let cols = (1..=L0_OUT)
            .min_by_key(|&c| {
                let rows = L0_OUT.div_ceil(c);
                let w = c * (TILE_W + IMAGE_SPACING);
                let h = rows * (TILE_H + IMAGE_SPACING);
                // minimise |w/h - 16/9|, i.e. |9w - 16h|
                (9 * w).abs_diff(16 * h)
            })
            .unwrap();
        let rows = L0_OUT.div_ceil(cols);
        let img_w = cols * TILE_W + (cols - 1) * IMAGE_SPACING;
        let img_h = rows * TILE_H + (rows - 1) * IMAGE_SPACING;

        #[expect(clippy::cast_possible_truncation)]
        let neuron_order = (0..L0_OUT as u16).collect::<ArrayVec<u16, L0_OUT>>();
        // the sorting is nice, but doesn’t look quite so pretty.
        // neuron_order.sort_by_key(|&n| {
        //     let start = n;
        //     let mean_abs: u64 = (0..INPUT)
        //         .map(|i| u64::from(self.l0_weights[i * L0_OUT + start as usize].unsigned_abs()))
        //         .sum();
        //     mean_abs
        // });
        let mut composite = Image::zeroed(img_w, img_h);
        for (loc, &neuron) in neuron_order.iter().enumerate() {
            let col = loc % cols;
            let row = loc / cols;
            let ox = col * (TILE_W + IMAGE_SPACING);
            let oy = row * (TILE_H + IMAGE_SPACING);
            let tile = self.neuron_image(neuron as usize);
            for ty in 0..TILE_H {
                for tx in 0..TILE_W {
                    composite.set(ox + tx, oy + ty, tile.pixel(tx, ty));
                }
            }
        }

        let path = path.join("composite.tga");

        composite.save_as_tga(path);
    }

    pub fn min_max_feature_weight(&self) -> (i16, i16) {
        let mut min = i16::MAX;
        let mut max = i16::MIN;
        for &f in &self.l0_weights.0 {
            if f < min {
                min = f;
            }
            if f > max {
                max = f;
            }
        }
        (min, max)
    }
}
