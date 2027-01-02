// SPDX-License-Identifier: AGPL-3.0-only

use std::{
    fmt::{Debug, Display, Formatter},
    num::NonZeroU16,
};

use crate::chess::{
    board::Rules,
    piece::PieceType,
    squareset::SquareSet,
    types::{File, Square},
};

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Move {
    data: NonZeroU16,
}

const _: () = assert!(std::mem::size_of::<Move>() == std::mem::size_of::<Option<Move>>());

const PROMO_FLAG_BITS: u16 = 0b1100_0000_0000_0000;
const EP_FLAG_BITS: u16 = 0b0100_0000_0000_0000;
const CASTLE_FLAG_BITS: u16 = 0b1000_0000_0000_0000;

#[repr(u16)]
#[derive(PartialEq, Eq, Debug)]
pub enum MoveFlags {
    Promotion = PROMO_FLAG_BITS,
    EnPassant = EP_FLAG_BITS,
    Castle = CASTLE_FLAG_BITS,
}

impl Move {
    const SQ_MASK: u16 = 0b11_1111;
    const TO_SHIFT: usize = 6;
    const PROMO_MASK: u16 = 0b11;
    const PROMO_SHIFT: usize = 12;

    pub fn new_with_promo(from: Square, to: Square, promotion: PieceType) -> Self {
        debug_assert_eq!(u16::from(from) & Self::SQ_MASK, u16::from(from));
        debug_assert_eq!(u16::from(to) & Self::SQ_MASK, u16::from(to));
        debug_assert_ne!(
            promotion,
            PieceType::Pawn,
            "attempted to construct promotion to pawn"
        );
        debug_assert_ne!(
            promotion,
            PieceType::King,
            "attempted to construct promotion to king"
        );
        let promotion = u16::from(promotion.inner()).wrapping_sub(1) & Self::PROMO_MASK; // can't promote to NO_PIECE or PAWN
        let data = u16::from(from)
            | (u16::from(to) << Self::TO_SHIFT)
            | (promotion << Self::PROMO_SHIFT)
            | MoveFlags::Promotion as u16;
        // SAFETY: data is always OR-ed with MoveFlags::Promotion, and so is always non-zero.
        let data = unsafe { NonZeroU16::new_unchecked(data) };
        Self { data }
    }

    pub fn new_with_flags(from: Square, to: Square, flags: MoveFlags) -> Self {
        debug_assert_ne!(
            flags,
            MoveFlags::Promotion,
            "promotion flag set without piece type"
        );
        debug_assert_eq!(u16::from(from) & Self::SQ_MASK, u16::from(from));
        debug_assert_eq!(u16::from(to) & Self::SQ_MASK, u16::from(to));
        debug_assert_ne!(from, to);
        let data = u16::from(from) | (u16::from(to) << Self::TO_SHIFT) | flags as u16;
        // SAFETY: data is always OR-ed with a MoveFlag, which are all non-zero, and so is always non-zero.
        let data = unsafe { NonZeroU16::new_unchecked(data) };
        Self { data }
    }

    pub fn new(from: Square, to: Square) -> Self {
        debug_assert_eq!(u16::from(from) & Self::SQ_MASK, u16::from(from));
        debug_assert_eq!(u16::from(to) & Self::SQ_MASK, u16::from(to));
        debug_assert_ne!(from, to);
        let data = u16::from(from) | (u16::from(to) << Self::TO_SHIFT);
        // SAFETY: this function is only called from within the movegen routines,
        // where we never create A1 -> A1 moves. This function is technically unsound
        // if called as Move::new(Square::A1, Square::A1).
        let data = unsafe { NonZeroU16::new_unchecked(data) };
        Self { data }
    }

    pub const fn from(self) -> Square {
        let index = (self.data.get() & Self::SQ_MASK) as u8;
        // SAFETY: SQ_MASK guarantees that this is in bounds.
        unsafe { Square::new_unchecked(index) }
    }

    pub const fn to(self) -> Square {
        let index = ((self.data.get() >> Self::TO_SHIFT) & Self::SQ_MASK) as u8;
        // SAFETY: SQ_MASK guarantees that this is in bounds.
        unsafe { Square::new_unchecked(index) }
    }

    pub fn promotion_type(self) -> Option<PieceType> {
        if self.is_promo() {
            // SAFETY: out-of-range values are made impossible by the mask.
            let output = unsafe {
                PieceType::from_index_unchecked(
                    ((self.data.get() >> Self::PROMO_SHIFT) & Self::PROMO_MASK) as u8 + 1,
                )
            };
            debug_assert!(output.legal_promo());
            Some(output)
        } else {
            None
        }
    }

    pub const fn is_promo(self) -> bool {
        (self.data.get() & PROMO_FLAG_BITS) == PROMO_FLAG_BITS
    }

    pub const fn is_ep(self) -> bool {
        (self.data.get() & EP_FLAG_BITS) != 0 && self.data.get() & CASTLE_FLAG_BITS == 0
    }

    pub const fn is_castle(self) -> bool {
        (self.data.get() & CASTLE_FLAG_BITS) != 0 && self.data.get() & EP_FLAG_BITS == 0
    }

    /// Handles castling moves, which are a bit weird.
    pub fn history_to_square(self) -> Square {
        if self.is_castle() {
            let to = self.to();
            let from = self.from();
            let to_rank = from.rank();
            if to > from {
                // kingside castling, king goes to the G file
                Square::from_rank_file(to_rank, File::G)
            } else {
                // queenside castling, king goes to the C file
                Square::from_rank_file(to_rank, File::C)
            }
        } else {
            self.to()
        }
    }

    pub fn is_valid(self) -> bool {
        let promotion = self.promotion_type();
        if promotion.is_some() && !self.is_promo() {
            // promotion type is set but not a promotion move
            return false;
        }
        promotion.is_none() || promotion.unwrap().legal_promo()
    }

    #[allow(dead_code)]
    pub const fn inner(self) -> u16 {
        self.data.get()
    }

    #[allow(dead_code)]
    pub fn from_raw(data: u16) -> Option<Self> {
        // this is just a safe `transmute`.
        NonZeroU16::new(data).map(|nz| Self { data: nz })
    }

    pub const fn display(self, rules: Rules) -> MoveDisplay {
        MoveDisplay { m: self, rules }
    }

    pub fn is_double_pawn_push_ranks(self) -> bool {
        let to = self.to().as_set();
        let from = self.from().as_set();
        (SquareSet::RANK_4 | SquareSet::RANK_5) & to != SquareSet::EMPTY
            && (SquareSet::RANK_2 | SquareSet::RANK_7) & from != SquareSet::EMPTY
    }
}

pub struct MoveDisplay {
    m: Move,
    rules: Rules,
}

impl Display for MoveDisplay {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        if self.rules == Rules::Chess960 {
            if let Some(promo) = self.m.promotion_type() {
                let pchar = promo.promo_char().unwrap_or('?');
                write!(f, "{}{}{pchar}", self.m.from(), self.m.to())?;
            } else {
                write!(f, "{}{}", self.m.from(), self.m.to())?;
            }
        } else {
            let mut to = self.m.to();
            // fix up castling moves for normal UCI.
            if self.m.is_castle() {
                to = match (self.m.from(), to) {
                    (Square::E1, Square::H1) => Square::G1,
                    (Square::E1, Square::A1) => Square::C1,
                    (Square::E8, Square::H8) => Square::G8,
                    (Square::E8, Square::A8) => Square::C8,
                    _ => to,
                };
            }
            if let Some(promo) = self.m.promotion_type() {
                let pchar = promo.promo_char().unwrap_or('?');
                write!(f, "{}{}{}", self.m.from(), to, pchar)?;
            } else {
                write!(f, "{}{}", self.m.from(), to)?;
            }
        }

        Ok(())
    }
}

impl Debug for Move {
    fn fmt(&self, f: &mut Formatter) -> Result<(), std::fmt::Error> {
        write!(
            f,
            "{}, bits: {:016b}",
            self.display(Rules::Classical),
            self.data.get()
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_simple_move() {
        use super::*;
        let m = Move::new(Square::A1, Square::B2);
        println!("{m:?}");
        println!("bitpattern: {:016b}", m.data);
        assert_eq!(m.from(), Square::A1);
        assert_eq!(m.to(), Square::B2);
        assert!(!m.is_ep());
        assert!(!m.is_castle());
        assert!(!m.is_promo());
        assert!(m.is_valid());
    }

    #[test]
    fn test_promotion() {
        use super::*;
        let m = Move::new_with_promo(Square::A7, Square::A8, PieceType::Queen);
        println!("{m:?}");
        println!("bitpattern: {:016b}", m.data);
        assert_eq!(m.from(), Square::A7);
        assert_eq!(m.to(), Square::A8);
        assert!(m.is_promo());
        assert!(!m.is_ep());
        assert!(!m.is_castle());
        assert_eq!(m.promotion_type(), Some(PieceType::Queen));
        assert!(m.is_valid());
    }

    #[test]
    fn test_all_square_combinations() {
        use super::*;
        use crate::chess::squareset::SquareSet;
        for from in SquareSet::FULL {
            for to in SquareSet::FULL.iter().filter(|s| *s < from) {
                let m = Move::new(from, to);
                assert_eq!(m.from(), from);
                assert_eq!(m.to(), to);
                assert!(!m.is_promo());
                assert!(!m.is_ep());
                assert!(!m.is_castle());
                assert!(m.is_valid());
            }
        }
    }

    #[test]
    fn test_nonclassical_castle_display_does_not_panic() {
        use super::*;

        let nonclassical = Move::new_with_flags(Square::F1, Square::G1, MoveFlags::Castle);
        assert_eq!(nonclassical.display(Rules::Classical).to_string(), "f1g1");
        assert_eq!(nonclassical.display(Rules::Chess960).to_string(), "f1g1");

        let classical = Move::new_with_flags(Square::E1, Square::H1, MoveFlags::Castle);
        assert_eq!(classical.display(Rules::Classical).to_string(), "e1g1");
        assert_eq!(classical.display(Rules::Chess960).to_string(), "e1h1");
    }
}
