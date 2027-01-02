// SPDX-License-Identifier: AGPL-3.0-only

use crate::{
    cfor,
    chess::{
        board::movegen::attacks_by_type_slow,
        piece::{Colour, Piece, PieceType},
        squareset::SquareSet,
        types::{File, Rank, Square},
    },
    nnue::network::{
        CONT_FEATURES, MERGE_KING_PLANES, MovedPiece, PAWN_TUPLE_FEATURES, PSQT_FEATURES,
        PsqtFeatureUpdate,
    },
};

/// wrapper to enforce bounds.
#[allow(clippy::module_name_repetitions)]
#[derive(Clone, Copy, Debug)]
pub struct PsqtFeatureIndex(usize);

impl PsqtFeatureIndex {
    /// Invariant: the result of this function is less than the number of NNUE input features (704),
    /// so it can be used to index a row of the feature-transformer matrix without bounds checking.
    #[allow(clippy::inline_always)]
    #[must_use]
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0
    }
}

pub fn psqt_index(colour: Colour, king: Square, f: PsqtFeatureUpdate) -> PsqtFeatureIndex {
    const COLOUR_STRIDE: usize = 64 * 6;
    const PIECE_STRIDE: usize = 64;

    let sq = if king.file() >= File::E {
        f.sq.flip_file()
    } else {
        f.sq
    }
    .relative_to(colour);

    let piece_type = f.piece.piece_type().index();
    let colour = (f.piece.colour().index() ^ colour.index())
        * usize::from(!MERGE_KING_PLANES || f.piece.piece_type() != PieceType::King);

    let idx = colour * COLOUR_STRIDE + piece_type * PIECE_STRIDE + sq.index();

    // SAFETY: important invariant being upheld here!!
    assert!(
        idx < PSQT_FEATURES,
        "attempt to construct illegal FeatureIndex."
    );
    PsqtFeatureIndex(idx)
}

/// For non-merged king planes.
pub fn psqt_index_full(colour: Colour, king: Square, f: PsqtFeatureUpdate) -> usize {
    const COLOUR_STRIDE: usize = 64 * 6;
    const PIECE_STRIDE: usize = 64;

    let sq = if king.file() >= File::E {
        f.sq.flip_file()
    } else {
        f.sq
    }
    .relative_to(colour);

    let piece_type = f.piece.piece_type().index();
    let colour = f.piece.colour().index() ^ colour.index();

    let idx = colour * COLOUR_STRIDE + piece_type * PIECE_STRIDE + sq.index();

    assert!(idx < 12 * 64);
    idx
}

/// `PIECE_TARGET_MAP[i][j]` is –1 if the interaction between piece-types
/// `i` and `j` is fully excluded from the feature-set. At time of writing,
/// all interactions involving kings are fully-excluded, as are
/// 
/// - PAWN   → BISHOP
/// - PAWN   → QUEEN
/// - BISHOP → QUEEN
/// - ROOK   → QUEEN
/// 
/// One might imagine that the diagonal (sans pawns) ought to be
/// fully-excluded too, since if symmetric-piece A attacks same-type B,
/// then B attacks A, and so the feature is redundant – but setting the diagonal to
/// –1 in this instance would remove *both* the forward and backward features.
/// Instead, we use “semi-exclusion” later in the feature-indexing process,
/// whereby we use the direction of the threat to conditionally filter it.
/// (c.f. documentation of “forwards” and “backwards” threats in `threat_index`).
/// 
/// If non-negative, it is a dense index for this victim type within the attacker’s
/// list of allowed targets – used as a component of the stride into the flat feature
/// array (see `ATTACK_INDEX`).
#[rustfmt::skip]
const PIECE_TARGET_MAP: [[i32; 6]; 6] = [
    [-1,  0, -1,  1, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [-1, -1, -1, -1, -1, -1],
];

/// `PIECE_TARGET_COUNT[i]` is the number of pieces that piece-type `i` can threaten,
/// according to `PIECE_TARGET_MAP`. This is the number of `Piece`s, not `PieceType`s,
/// so it can exceed 6.
const PIECE_TARGET_COUNT: [i32; 6] = {
    let mut count = [0; 6];
    cfor!(let mut i = 0; i < 6; i += 1; {
        let mut c = 0;
        cfor!(let mut j = 0; j < 6; j += 1; {
            if PIECE_TARGET_MAP[i][j] != -1 {
                c += 1;
            }
        });
        count[i] = 2 * c;
    });
    count
};

/// Given a piece, generate the table mapping a from-square and a to-square to
/// the number of squares attacked by that piece from the from-square that are
/// “backwards” from the to-square.
const fn generate_piece_index(piece: Piece) -> [[u8; 64]; 64] {
    #![expect(clippy::cast_possible_truncation)]

    let mut table = [[0; 64]; 64];

    cfor!(let mut from_index = 0; from_index < 64; from_index += 1; {
        let from = Square::new_clamped(from_index);
        // Create an attack-mask of this piece, standing on an empty board.
        let pseudo_attacks = attacks_by_type_slow(piece, from, SquareSet::EMPTY);
        cfor!(let mut to_index = 0; to_index < 64; to_index += 1; {
            // We then create a mask of all the places this piece attacks
            // that intersect with the squares *prior* to the second square.
            // e.g. if we have a queen in the center of the board, on D5:
            // \ . . | . . / .
            // . \ . | . / . .
            // . . \ | / . . .
            // — — — Q — — — —
            // . . / | \ . . .
            // . / . | . \ . .
            // / . . | . . \ .
            // . . . | . . . \
            // and we select D4 as our `to_index`, we get this mask:
            // D4 = 27, D4.as_set() = 0x8000000, and subtracting one,
            // we get the mask 0x7ffffff, which looks like this:
            // . . . . . . . .
            // . . . . . . . .
            // . . . Q . . . .
            // X X X T . . . .
            // X X X X X X X X
            // X X X X X X X X
            // X X X X X X X X
            // as such, for [QUEEN][D5][D4], we have this:
            // . . . . . . . .
            // . . . . . . . .
            // . . . . . . . .
            // . . . Q . . . .
            // . . / . . . . .
            // . / . | . \ . .
            // / . . | . . \ .
            // . . . | . . . \
            let mask = pseudo_attacks.inner() & ((1u64 << to_index) - 1);
            // We then store the number of active squares, which in
            // the case of our example, is 3 + 3 + 3 = 9.
            table[from.index()][to_index] = mask.count_ones() as u8;
        });
    });

    table
}

/// This table stores, given a piece, a from-square, and a to-square,
/// the number of squares that piece attacks from the from-square that
/// are “backward” from the to-square.
///
/// This table is responsible for compressing victim squares down from
/// the full 0–63 range down to whatever range is actually relevant
/// for distinguishing victims – i.e. only a subset of to-squares are
/// actually attackable from the from-square, so they can be compressed.
///
/// For example, given `[QUEEN][D5][D4]`
/// ```text
/// . . . . . . . . 8
/// . . . . . . . . 7
/// . . . . . . . . 6
/// . . . Q . . . . 5
/// . . / T . . . . 4
/// . / . | . \ . . 3
/// / . . | . . \ . 2
/// . . . | . . . \ 1
/// A B C D E F G H
/// ```
/// The victim squares are C4, B3, D3, F3, A2, D2, G2, D1, H1.
/// This table thus compresses those down to indices in 0–8.
///
/// This is achieved by storing the *number of attackable
/// squares prior to the to-square* – so for D4, as in the
/// example, the index is 9, as there are 9 squares prior
/// to D4 that the Queen could attack.
static PIECE_INDEX: [[[u8; 64]; 64]; 12] = {
    let mut table = [[[0; 64]; 64]; 12];

    cfor!(let mut piece = 0; piece < 12; piece += 1; {
        // As all pieces bar pawns are symmetric, we
        // could reduce our calls to generate_piece_index
        // from 12 to 7, but this is perfectly neat.
        table[piece as usize] = generate_piece_index(Piece::from_index(piece).unwrap());
    });

    table
};

/// An offset into a piece-square block of the feature array.
pub struct Offset {
    /// `indices[piece]` is a tuple `(piece_offset, offset)` where:
    /// - `piece_offset` is the total number of attack
    ///   squares for this piece, summed across all 64 squares.
    /// - offset is the running global offset into the flat
    ///   feature array, accumulated over all prior pieces.
    ///   This is computed by summing `PIECE_TARGET_COUNT[pt] * piece_offset`
    ///   for each preceding piece in the `(colour, piece_type)` iteration order.
    pub indices: [(i32, i32); 12],
    /// `offsets[piece][sq]` is the cumulative count of
    /// attack squares for `piece` over all squares prior to `sq`.
    /// This converts a `(piece, square)` pair into a flat
    /// offset within that piece's block of the feature array.
    pub offsets: [[u32; 64]; 12],
}

/// Stores offsets of `(piece, from_square)` blocks.
static OFFSET: Offset = {
    let mut dst = Offset {
        indices: [(0, 0); 12],
        offsets: [[0; 64]; 12],
    };

    let mut offset = 0;

    cfor!(let mut colour = 0; colour < 2; colour += 1; {
        let colour = Colour::new(colour != 0);
        cfor!(let mut pt_idx = 0; pt_idx < 6; pt_idx += 1; {
            let piece_type = PieceType::new(pt_idx).unwrap();
            let piece = Piece::new(colour, piece_type);
            let mut piece_offset = 0;
            cfor!(let mut sq_idx = 0; sq_idx < 64; sq_idx += 1; {
                let sq = Square::new_clamped(sq_idx);
                dst.offsets[piece as usize][sq as usize] = piece_offset;
                if !matches!((piece_type, sq.rank()), (PieceType::Pawn, Rank::One | Rank::Eight)) {
                    let attacks = attacks_by_type_slow(piece, sq, SquareSet::EMPTY);
                    piece_offset += attacks.count();
                }
            });
            dst.indices[piece as usize] = (piece_offset.cast_signed(), offset);
            offset += PIECE_TARGET_COUNT[piece_type as usize] * piece_offset.cast_signed();
        });
    });

    dst
};

/// `ATTACK_INDEX[attacker][victim][forwards]` gives the
/// base feature index for a given (attacker, victim, direction)
/// combination, or `u32::MAX` as a sentinel meaning “excluded”.
///
/// The [forwards] dimension handles semi-exclusion.
static ATTACK_INDEX: [[[u32; 2]; 12]; 12] = {
    let mut dst = [[[0; 2]; 12]; 12];

    cfor!(let mut attacker_idx = 0; attacker_idx < 12; attacker_idx += 1; {
        let attacker = Piece::from_index(attacker_idx).unwrap();
        cfor!(let mut victim_idx = 0; victim_idx < 12; victim_idx += 1; {
            let victim = Piece::from_index(victim_idx).unwrap();

            let opposed = attacker.colour() as u8 != victim.colour() as u8;
            let map = PIECE_TARGET_MAP[attacker.piece_type() as usize][victim.piece_type() as usize];

            let semi_excluded = attacker.piece_type() as u8 == victim.piece_type() as u8
                && (opposed || attacker.piece_type() as u8 != PieceType::Pawn as u8);
            let full_excluded = map == -1;

            // `offset` is a global offset for this attacker piece.
            let (piece_offset, offset) = OFFSET.indices[attacker as usize];

            // `colour_base` accounts for victim colour, shifting up
            // by half the target space when black.
            let colour_base = victim.colour() as i32 * (PIECE_TARGET_COUNT[attacker.piece_type() as usize] / 2);
            // map is the local target index from PIECE_TARGET_MAP,
            // i.e. which sort of attacker → victim interaction we’re doing.
            // multiplying by piece_offset then strides us along.
            let feature = offset + (colour_base + map) * piece_offset;
            assert!(full_excluded || feature >= 0, "all permitted features must be non-negative");
            #[expect(clippy::cast_sign_loss)]
            let feature = feature as u32;

            // some of the above work has been done on garbage values,
            // but gets screened out here.
            dst[attacker as usize][victim as usize][0] = if full_excluded { u32::MAX } else { feature };
            dst[attacker as usize][victim as usize][1] = if full_excluded || semi_excluded { u32::MAX } else { feature };
        });
    });

    dst
};

/// `MOVE_INDEX[piece][from][to]` gives the compressed feature index for a move.
static MOVE_INDEX: [[[u16; 64]; 64]; 6] = {
    let mut dst = [[[0; 64]; 64]; 6];
    let mut next = 0;
    cfor!(let mut piece = 0; piece < 6; piece += 1; {
        cfor!(let mut from = 0; from < 64; from += 1; {
            let sq = Square::new_clamped(from);
            // everything is mover-relative.
            let white = Piece::from_index(2 * piece).unwrap();
            let attacks = attacks_by_type_slow(white, sq, SquareSet::EMPTY).inner();
            let targets = match (piece, from / 8) {
                // no pawn moves on backranks
                (0, 0 | 7) => 0,
                // add two forward-moves
                (0, 1) => attacks | 0x10100 << from,
                // add one forward-move
                (0, _) => attacks | 0x100 << from,
                // castling can always cause kings to land on C/G,
                // or F/B under mirroring. This is bad encoding and
                // should have been K×R.
                (5, 0) => attacks | 0b0110_0110,
                // everything else is handled fine by regular attack
                // calculation.
                _ => attacks,
            };
            // splat increasing indexes to LUT.
            cfor!(let mut to = 0; to < 64; to += 1; {
                if targets >> to & 1 != 0 {
                    dst[piece as usize][from as usize][to] = next;
                    next += 1;
                }
            });
        });
    });
    assert!(next as usize * 4 == CONT_FEATURES);
    dst
};

/// Compute an index from 0 to `THREAT_FEATURES` representing the given threat,
/// for use in the NNUE feature transformer. Also returns a flag, `false` when
/// the index is excluded from the feature-set. It is erroneous to use the idx
/// when the first value of the tuple is `false`. This is done in spite of the
/// availability of `Option<T>` for the sake of branchless serialisation.
pub fn threat_index(
    colour: Colour,
    // The king’s position is relevant for horizontal mirroring, but is not part of the feature index itself.
    king: Square,
    // The piece giving the threat.
    mut attacker: Piece,
    // The piece being threatened.
    mut victim: Piece,
    // The square upon which the attacker stands.
    mut from: Square,
    // The square being attacked (i.e. the victim’s square).
    mut to: Square,
) -> (bool, u32) {
    // All threat indices are reversed for black.
    if colour == Colour::Black {
        attacker = attacker.flip_colour();
        victim = victim.flip_colour();

        from = from.flip_rank();
        to = to.flip_rank();
    }

    // All features are mirrored when the king is on the right half of the board.
    if king.file() >= File::E {
        from = from.flip_file();
        to = to.flip_file();
    }

    // If two pieces of the same type are threatening each other,
    // this fact is deducible from the fact that the pieces are
    // of the same type, and one is attacking t’other. As such,
    // some feature indices are eliminable, and whether the attack
    // is “forwards” on the board is used to spot this kind of situation.
    let forwards = from.index() < to.index();

    // `ATTACK_INDEX` selects the block for this
    // `(attacker, victim, direction)` combination
    // (or signals exclusion if index = THREAT_FEATURES)
    let attack_index = ATTACK_INDEX[attacker][victim][usize::from(forwards)];
    // `OFFSET.offsets` selects the sub-block for the attacker’s
    // from-square within that attacker’s feature space.
    let offset = OFFSET.offsets[attacker][from];
    // The number of squares the attacker strikes when standing
    // upon `from` that are “backward” from `to`. This can be
    // viewed as *compressing* the range of `to` from 0..64 down
    // to 0..<relevant number of distinct victim squares>
    let piece_index = u32::from(PIECE_INDEX[attacker][from][to]);

    (
        attack_index != u32::MAX,
        attack_index.wrapping_add(offset).wrapping_add(piece_index),
    )
}

pub fn pawn_compressed_index(
    colour: Colour,
    king: Square,
    pawn_colour: Colour,
    mut sq: Square,
) -> u16 {
    if colour == Colour::Black {
        sq = sq.flip_rank();
    }
    if king.file() >= File::E {
        sq = sq.flip_file();
    }
    let offset = u16::from(colour != pawn_colour) * 48;
    offset + u16::from(sq) - 8
}

pub fn pawn_pawn_index(
    colour: Colour,
    king: Square,
    a: Colour,
    a_sq: Square,
    b: Colour,
    b_sq: Square,
) -> u16 {
    let a_idx = pawn_compressed_index(colour, king, a, a_sq);
    let b_idx = pawn_compressed_index(colour, king, b, b_sq);
    let hi = max!(a_idx, b_idx);
    let lo = min!(a_idx, b_idx);
    let idx = hi * (hi - 1) / 2 + lo;
    debug_assert!(usize::from(idx) < PAWN_TUPLE_FEATURES);
    idx
}

pub fn cont_index(colour: Colour, king: Square, ply: usize, mv: MovedPiece) -> usize {
    let mover = mv.piece.colour();
    let mut from = mv.from.relative_to(mover);
    let mut to = mv.to.relative_to(mover);
    if king.file() >= File::E {
        from = from.flip_file();
        to = to.flip_file();
    }
    let table = 2 * ply + usize::from(mover == colour);
    table * (CONT_FEATURES / 4) + usize::from(MOVE_INDEX[mv.piece.piece_type()][from][to])
}
