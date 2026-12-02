//! Standard 4x4 2048 bitboard engine.
//!
//! Each of the 16 cells is stored as a 4-bit rank (0 = empty, 1 = 2, ..., 15 = 32768)
//! packed in row-major order into a single `u64`.

use rand::Rng;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Direction {
    Left = 0,
    Right = 1,
    Up = 2,
    Down = 3,
}

impl Direction {
    pub const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Up, Self::Down];
}

/// 4x4 2048 board packed into 64 bits (4 bits per tile, row-major).
/// Cell `i` (row `i / 4`, col `i % 4`) occupies bits `(4 * i)..(4 * i + 4)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Board(pub u64);

struct SlideTables {
    left: Box<[u16; 65536]>,
    right: Box<[u16; 65536]>,
    score: Box<[u32; 65536]>,
}

static TABLES: LazyLock<SlideTables> = LazyLock::new(build_slide_tables);

fn slide_row_left_ref(row: u16) -> (u16, u32) {
    let mut line = [
        (row & 0xF) as u8,
        ((row >> 4) & 0xF) as u8,
        ((row >> 8) & 0xF) as u8,
        ((row >> 12) & 0xF) as u8,
    ];
    let mut compact = [0u8; 4];
    let mut len = 0usize;
    for &v in &line {
        if v != 0 {
            compact[len] = v;
            len += 1;
        }
    }
    let mut out = [0u8; 4];
    let mut out_len = 0usize;
    let mut score = 0u32;
    let mut i = 0usize;
    while i < len {
        if i + 1 < len && compact[i] == compact[i + 1] {
            // Cap rank at 15 (32768) to preserve 4-bit packing; standard score still uses merged rank.
            let next_rank = (compact[i] + 1).min(15);
            out[out_len] = next_rank;
            score += 1u32 << (compact[i] as u32 + 1);
            out_len += 1;
            i += 2;
        } else {
            out[out_len] = compact[i];
            out_len += 1;
            i += 1;
        }
    }
    line = out;
    let packed = (line[0] as u16)
        | ((line[1] as u16) << 4)
        | ((line[2] as u16) << 8)
        | ((line[3] as u16) << 12);
    (packed, score)
}

#[inline]
fn reverse_row(row: u16) -> u16 {
    ((row & 0x000F) << 12)
        | ((row & 0x00F0) << 4)
        | ((row & 0x0F00) >> 4)
        | ((row & 0xF000) >> 12)
}

fn build_slide_tables() -> SlideTables {
    let mut left = vec![0u16; 65536].into_boxed_slice();
    let mut right = vec![0u16; 65536].into_boxed_slice();
    let mut score = vec![0u32; 65536].into_boxed_slice();

    for r in 0..65536u32 {
        let row = r as u16;
        let (l, s) = slide_row_left_ref(row);
        left[r as usize] = l;
        score[r as usize] = s;
        let rev = reverse_row(row);
        let (rl, _) = slide_row_left_ref(rev);
        right[r as usize] = reverse_row(rl);
    }

    SlideTables {
        left: left.try_into().unwrap(),
        right: right.try_into().unwrap(),
        score: score.try_into().unwrap(),
    }
}

/// Ensures lookup tables are initialized before timed benchmarks.
pub fn init_tables() {
    let _ = &*TABLES;
}

impl Board {
    /// Creates a new board with two standard random spawns (90% 2, 10% 4).
    #[inline]
    pub fn new(rng: &mut impl Rng) -> Self {
        let mut b = Self(0);
        b.spawn(rng);
        b.spawn(rng);
        b
    }

    /// Constructs a board from 16 tile values (0, 2, 4, ..., 32768).
    pub fn from_values(tiles: [u32; 16]) -> Option<Self> {
        let mut bits = 0u64;
        for (i, &v) in tiles.iter().enumerate() {
            let rank = if v == 0 {
                0u64
            } else if v >= 2 && v.is_power_of_two() {
                let r = v.trailing_zeros();
                if r > 15 {
                    return None;
                }
                r as u64
            } else {
                return None;
            };
            bits |= rank << (4 * i);
        }
        Some(Self(bits))
    }

    /// Constructs a board from 16 tile ranks (0..=15).
    #[inline]
    pub fn from_ranks(ranks: [u8; 16]) -> Self {
        let mut bits = 0u64;
        for (i, &r) in ranks.iter().enumerate() {
            bits |= ((r & 0xF) as u64) << (4 * i);
        }
        Self(bits)
    }

    /// Returns the 16 cell ranks (0..=15) in row-major order.
    #[inline(always)]
    pub fn ranks(self) -> [u8; 16] {
        let mut x = self.0;
        let mut out = [0u8; 16];
        for slot in &mut out {
            *slot = (x & 0xF) as u8;
            x >>= 4;
        }
        out
    }

    /// Returns the 16 tile values (0, 2, 4, ..., 32768).
    pub fn values(self) -> [u32; 16] {
        self.ranks().map(|r| if r == 0 { 0 } else { 1u32 << r })
    }

    /// Returns the rank (0..=15) at cell index `idx` (0..16).
    #[allow(dead_code)]
    #[inline(always)]
    pub fn rank_at(self, idx: usize) -> u8 {
        ((self.0 >> (4 * idx)) & 0xF) as u8
    }

    /// Returns the maximum rank (0..=15) on the board.
    #[inline(always)]
    pub fn max_rank(self) -> u8 {
        let mut x = self.0;
        let mut m = 0u8;
        while x != 0 {
            let r = (x & 0xF) as u8;
            if r > m {
                m = r;
            }
            x >>= 4;
        }
        m
    }

    /// Returns the maximum tile value (0, 2, 4, ..., 32768).
    #[inline(always)]
    pub fn max_tile(self) -> u32 {
        let r = self.max_rank();
        if r == 0 { 0 } else { 1u32 << r }
    }

    /// Returns the sum of all tile values on the board.
    #[inline(always)]
    pub fn tile_sum(self) -> u32 {
        let mut x = self.0;
        let mut sum = 0u32;
        while x != 0 {
            let r = (x & 0xF) as u32;
            if r != 0 {
                sum += 1u32 << r;
            }
            x >>= 4;
        }
        sum
    }

    /// Fast branchless empty-cell count (0..=16).
    #[inline(always)]
    pub fn empty_count(self) -> u32 {
        let mut x = self.0;
        x |= (x >> 2) & 0x3333_3333_3333_3333;
        x |= x >> 1;
        x = !x & 0x1111_1111_1111_1111;
        x.count_ones()
    }

    /// Returns a 16-bit mask where bit `i` is 1 iff cell `i` is empty.
    #[inline(always)]
    pub fn empty_mask(self) -> u16 {
        let mut mask = 0u16;
        let mut x = self.0;
        for i in 0..16 {
            if (x & 0xF) == 0 {
                mask |= 1u16 << i;
            }
            x >>= 4;
        }
        mask
    }

    /// Transposes the 4x4 board across the main diagonal.
    #[inline(always)]
    pub fn transpose(self) -> Self {
        let x = self.0;
        let a1 = x & 0xF0F0_0F0F_F0F0_0F0F;
        let a2 = x & 0x0000_F0F0_0000_F0F0;
        let a3 = x & 0x0F0F_0000_0F0F_0000;
        let a = a1 | (a2 << 12) | (a3 >> 12);
        let b1 = a & 0xFF00_FF00_00FF_00FF;
        let b2 = a & 0x00FF_00FF_0000_0000;
        let b3 = a & 0x0000_0000_FF00_FF00;
        Self(b1 | (b2 >> 24) | (b3 << 24))
    }

    /// Slides the board in `dir`. Returns `Some((afterstate, merge_reward))` if legal.
    #[inline(always)]
    pub fn slide(self, dir: Direction) -> Option<(Self, u32)> {
        let t = &*TABLES;
        match dir {
            Direction::Left => {
                let r0 = (self.0 & 0xFFFF) as usize;
                let r1 = ((self.0 >> 16) & 0xFFFF) as usize;
                let r2 = ((self.0 >> 32) & 0xFFFF) as usize;
                let r3 = ((self.0 >> 48) & 0xFFFF) as usize;
                let next = (t.left[r0] as u64)
                    | ((t.left[r1] as u64) << 16)
                    | ((t.left[r2] as u64) << 32)
                    | ((t.left[r3] as u64) << 48);
                if next == self.0 {
                    None
                } else {
                    let s = t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3];
                    Some((Self(next), s))
                }
            }
            Direction::Right => {
                let r0 = (self.0 & 0xFFFF) as usize;
                let r1 = ((self.0 >> 16) & 0xFFFF) as usize;
                let r2 = ((self.0 >> 32) & 0xFFFF) as usize;
                let r3 = ((self.0 >> 48) & 0xFFFF) as usize;
                let next = (t.right[r0] as u64)
                    | ((t.right[r1] as u64) << 16)
                    | ((t.right[r2] as u64) << 32)
                    | ((t.right[r3] as u64) << 48);
                if next == self.0 {
                    None
                } else {
                    let s = t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3];
                    Some((Self(next), s))
                }
            }
            Direction::Up => {
                let tr = self.transpose().0;
                let r0 = (tr & 0xFFFF) as usize;
                let r1 = ((tr >> 16) & 0xFFFF) as usize;
                let r2 = ((tr >> 32) & 0xFFFF) as usize;
                let r3 = ((tr >> 48) & 0xFFFF) as usize;
                let next_tr = (t.left[r0] as u64)
                    | ((t.left[r1] as u64) << 16)
                    | ((t.left[r2] as u64) << 32)
                    | ((t.left[r3] as u64) << 48);
                if next_tr == tr {
                    None
                } else {
                    let s = t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3];
                    Some((Self(next_tr).transpose(), s))
                }
            }
            Direction::Down => {
                let tr = self.transpose().0;
                let r0 = (tr & 0xFFFF) as usize;
                let r1 = ((tr >> 16) & 0xFFFF) as usize;
                let r2 = ((tr >> 32) & 0xFFFF) as usize;
                let r3 = ((tr >> 48) & 0xFFFF) as usize;
                let next_tr = (t.right[r0] as u64)
                    | ((t.right[r1] as u64) << 16)
                    | ((t.right[r2] as u64) << 32)
                    | ((t.right[r3] as u64) << 48);
                if next_tr == tr {
                    None
                } else {
                    let s = t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3];
                    Some((Self(next_tr).transpose(), s))
                }
            }
        }
    }

    /// Places a tile of `rank` (1 for 2, 2 for 4) into empty cell `pos` (0..16).
    #[inline(always)]
    pub fn with_spawn(self, pos: usize, rank: u8) -> Self {
        Self(self.0 | ((rank as u64) << (4 * pos)))
    }

    /// Spawns a standard random tile (uniform empty cell, 90% 2 / 10% 4).
    #[inline]
    pub fn spawn(&mut self, rng: &mut impl Rng) -> bool {
        let mut empties = [0u8; 16];
        let mut count = 0usize;
        let mut x = self.0;
        for i in 0..16u8 {
            if (x & 0xF) == 0 {
                empties[count] = i;
                count += 1;
            }
            x >>= 4;
        }
        if count == 0 {
            return false;
        }
        let pos = empties[rng.gen_range(0..count)] as usize;
        let rank: u8 = if rng.gen_range(0..10u8) < 9 { 1 } else { 2 };
        self.0 |= (rank as u64) << (4 * pos);
        true
    }

    /// Returns true if no legal slide exists in any direction.
    #[allow(dead_code)]
    #[inline]
    pub fn is_terminal(self) -> bool {
        self.slide(Direction::Left).is_none()
            && self.slide(Direction::Right).is_none()
            && self.slide(Direction::Up).is_none()
            && self.slide(Direction::Down).is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    fn ref_slide(tiles: [u32; 16], dir: Direction) -> Option<([u32; 16], u32)> {
        let idx = |line: usize, offset: usize| match dir {
            Direction::Left => 4 * line + offset,
            Direction::Right => 4 * line + 3 - offset,
            Direction::Up => 4 * offset + line,
            Direction::Down => 4 * (3 - offset) + line,
        };
        let mut next = [0u32; 16];
        let mut reward = 0u32;
        for line in 0..4 {
            let mut vals = Vec::with_capacity(4);
            for offset in 0..4 {
                let v = tiles[idx(line, offset)];
                if v != 0 {
                    vals.push(v);
                }
            }
            let mut out = 0usize;
            let mut i = 0usize;
            while i < vals.len() {
                if i + 1 < vals.len() && vals[i] == vals[i + 1] {
                    let merged = vals[i] * 2;
                    next[idx(line, out)] = merged;
                    reward += merged;
                    out += 1;
                    i += 2;
                } else {
                    next[idx(line, out)] = vals[i];
                    out += 1;
                    i += 1;
                }
            }
        }
        (next != tiles).then_some((next, reward))
    }

    #[test]
    fn merges_once_per_tile() {
        for dir in Direction::ALL {
            let mut tiles = [0u32; 16];
            for offset in 0..4 {
                let pos = match dir {
                    Direction::Left => offset,
                    Direction::Right => 3 - offset,
                    Direction::Up => 4 * offset,
                    Direction::Down => 4 * (3 - offset),
                };
                tiles[pos] = 2;
            }
            let b = Board::from_values(tiles).unwrap();
            let (next, score) = b.slide(dir).unwrap();
            assert_eq!(score, 8);
            let expected = ref_slide(tiles, dir).unwrap();
            assert_eq!(next.values(), expected.0);
        }
    }

    #[test]
    fn bitboard_matches_reference_on_10000_random_boards() {
        let mut rng = StdRng::seed_from_u64(123456);
        for _ in 0..10_000 {
            let mut ranks = [0u8; 16];
            for r in &mut ranks {
                *r = if rng.gen_bool(0.35) {
                    0
                } else {
                    rng.gen_range(1..=13)
                };
            }
            let b = Board::from_ranks(ranks);
            let vals = b.values();
            assert_eq!(
                b.empty_count() as usize,
                vals.iter().filter(|&&v| v == 0).count()
            );
            assert_eq!(b.max_tile(), *vals.iter().max().unwrap());
            assert_eq!(b.tile_sum(), vals.iter().sum::<u32>());
            assert_eq!(b.transpose().transpose(), b);

            for dir in Direction::ALL {
                let got = b.slide(dir).map(|(nb, s)| (nb.values(), s));
                let exp = ref_slide(vals, dir);
                assert_eq!(got, exp, "mismatch on dir {dir:?} for {vals:?}");
            }
        }
    }

    #[test]
    fn spawn_statistics_follow_standard_rules() {
        let mut rng = StdRng::seed_from_u64(999);
        let mut twos = 0usize;
        let mut fours = 0usize;
        for _ in 0..20_000 {
            let mut b = Board(0);
            assert!(b.spawn(&mut rng));
            assert_eq!(b.empty_count(), 15);
            match b.max_tile() {
                2 => twos += 1,
                4 => fours += 1,
                other => panic!("unexpected spawned tile {other}"),
            }
        }
        let ratio = twos as f64 / (twos + fours) as f64;
        assert!((ratio - 0.9).abs() < 0.01, "spawn 2 ratio was {ratio}");
    }
}
