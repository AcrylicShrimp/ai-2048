//! Ultra-fast C-ABI 2048 bitboard engine, Exact 1-Step Expectimax target expander,
//! 3-Pool Stratified EnvPool, and Lockstep Multi-Game Batched 1/2/3/4-Ply Expectimax
//! for driving PyTorch CUDA `RelNet v3-Pure` at full RTX 4090 utilization.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::slice;
use std::sync::LazyLock;

// ---- Standard 4x4 2048 Bitboard Engine ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Direction {
    Left = 0,
    Right = 1,
    Up = 2,
    Down = 3,
}

impl Direction {
    const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Up, Self::Down];
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Board(u64);

struct SlideTables {
    left: Box<[u16; 65536]>,
    right: Box<[u16; 65536]>,
    score: Box<[u32; 65536]>,
}

static TABLES: LazyLock<SlideTables> = LazyLock::new(build_slide_tables);

fn slide_row_left_ref(row: u16) -> (u16, u32) {
    let line = [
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
    let packed = (out[0] as u16)
        | ((out[1] as u16) << 4)
        | ((out[2] as u16) << 8)
        | ((out[3] as u16) << 12);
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

impl Board {
    #[inline]
    fn new(rng: &mut impl Rng) -> Self {
        let mut b = Self(0);
        b.spawn(rng);
        b.spawn(rng);
        b
    }

    #[inline(always)]
    fn ranks(self) -> [u8; 16] {
        let mut x = self.0;
        let mut out = [0u8; 16];
        for slot in &mut out {
            *slot = (x & 0xF) as u8;
            x >>= 4;
        }
        out
    }

    #[inline(always)]
    fn max_tile(self) -> u32 {
        let mut x = self.0;
        let mut m = 0u8;
        while x != 0 {
            let r = (x & 0xF) as u8;
            if r > m {
                m = r;
            }
            x >>= 4;
        }
        if m == 0 { 0 } else { 1u32 << m }
    }

    #[inline(always)]
    fn tile_sum(self) -> u32 {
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

    #[inline(always)]
    fn empty_mask(self) -> u16 {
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

    #[inline(always)]
    fn transpose(self) -> Self {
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

    #[inline(always)]
    fn flip_v(self) -> Self {
        let x = self.0;
        Self(
            ((x & 0x0000_0000_0000_FFFF) << 48)
                | ((x & 0x0000_0000_FFFF_0000) << 16)
                | ((x & 0x0000_FFFF_0000_0000) >> 16)
                | ((x & 0xFFFF_0000_0000_0000) >> 48),
        )
    }

    #[inline(always)]
    fn flip_h(self) -> Self {
        let x = self.0;
        Self(
            ((x & 0x000F_000F_000F_000F) << 12)
                | ((x & 0x00F0_00F0_00F0_00F0) << 4)
                | ((x & 0x0F00_0F00_0F00_0F00) >> 4)
                | ((x & 0xF000_F000_F000_F000) >> 12),
        )
    }

    /// Branchless exact D4-canonical bitboard (minimum u64 across all 8 symmetries).
    #[inline(always)]
    fn canonical_d4(self) -> Self {
        let a = self;
        let b = a.flip_h();
        let c = a.flip_v();
        let d = b.flip_v();
        let t = a.transpose();
        let e = t.flip_h();
        let f = t.flip_v();
        let g = e.flip_v();
        let m1 = a.0.min(b.0).min(c.0).min(d.0);
        let m2 = t.0.min(e.0).min(f.0).min(g.0);
        Self(m1.min(m2))
    }

    #[inline(always)]
    fn slide(self, dir: Direction) -> Option<(Self, u32)> {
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
                    Some((Self(next), t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3]))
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
                    Some((Self(next), t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3]))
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
                    Some((
                        Self(next_tr).transpose(),
                        t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3],
                    ))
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
                    Some((
                        Self(next_tr).transpose(),
                        t.score[r0] + t.score[r1] + t.score[r2] + t.score[r3],
                    ))
                }
            }
        }
    }

    #[inline(always)]
    fn with_spawn(self, pos: usize, rank: u8) -> Self {
        Self(self.0 | ((rank as u64) << (4 * pos)))
    }

    #[inline]
    fn spawn(&mut self, rng: &mut impl Rng) -> bool {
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
        let rank: u8 = if rng.gen_range(0..10u8) == 0 { 2 } else { 1 };
        *self = self.with_spawn(pos, rank);
        true
    }

    #[inline]
    fn is_terminal(self) -> bool {
        if self.empty_mask() != 0 {
            return false;
        }
        for dir in Direction::ALL {
            if self.slide(dir).is_some() {
                return false;
            }
        }
        true
    }
}

// ---- RelNet v3-Pure Structural Feature Extraction ----

const GEOM_PAIR: [[u8; 16]; 16] = {
    let mut tbl = [[0u8; 16]; 16];
    let mut i = 0;
    while i < 16 {
        let r1 = i / 4;
        let c1 = i % 4;
        let mut j = 0;
        while j < 16 {
            let r2 = j / 4;
            let c2 = j % 4;
            let dr = if r1 >= r2 { r1 - r2 } else { r2 - r1 };
            let dc = if c1 >= c2 { c1 - c2 } else { c2 - c1 };
            let (a, b) = if dr <= dc { (dr, dc) } else { (dc, dr) };
            let idx = match (a, b) {
                (0, 0) => 0,
                (0, 1) => 1,
                (0, 2) => 2,
                (0, 3) => 3,
                (1, 1) => 4,
                (1, 2) => 5,
                (1, 3) => 6,
                (2, 2) => 7,
                (2, 3) => 8,
                _ => 9,
            };
            tbl[i][j] = idx;
            j += 1;
        }
        i += 1;
    }
    tbl
};

#[inline(always)]
fn diff_category(ri: u8, rj: u8) -> u8 {
    if ri == 0 && rj == 0 {
        0
    } else if ri == 0 {
        1
    } else if rj == 0 {
        2
    } else {
        match (ri as i8) - (rj as i8) {
            0 => 3,
            1 => 4,
            -1 => 5,
            2 => 6,
            -2 => 7,
            d if d >= 3 => 8,
            _ => 9,
        }
    }
}

#[inline]
fn extract_one(board: Board, rel: &mut [u8], low: &mut [u8], edges: &mut [u8], scalars: &mut [f32]) {
    let r = board.ranks();
    let mut r_max = 0u8;
    let mut empty = 0u8;
    for &v in &r {
        if v == 0 {
            empty += 1;
        } else if v > r_max {
            r_max = v;
        }
    }
    for i in 0..16 {
        let v = r[i];
        if v == 0 {
            rel[i] = 0;
            low[i] = 0;
        } else {
            // Strictly scale-invariant relative rank cap:
            // 1..=8 = top 8 ranks (r_max..r_max-7), 9 = all smaller tiles (<= r_max-8).
            // Prevents e_rel[13/14/15] from acting as a secret e_abs lookup table on 2-tiles,
            // while low_tok + pairwise diff_category preserve 100% of small-tile merge chains!
            rel[i] = 1 + (r_max - v).min(8);
            low[i] = if v <= 3 { v } else { 0 };
        }
    }
    for i in 0..16 {
        let ri = r[i];
        let g_row = &GEOM_PAIR[i];
        let base = i * 16;
        for j in 0..16 {
            edges[base + j] = g_row[j] * 10 + diff_category(ri, r[j]);
        }
    }
    // Strictly scale-invariant global scalars: ONLY empty_norm (zero r_max / tile_sum leakage!)
    scalars[0] = 0.0;
    scalars[1] = (empty as f32) / 16.0;
    scalars[2] = 0.0;
}

fn extract_slice_par(boards: &[Board], out_rel: &mut [u8], out_low: &mut [u8], out_edges: &mut [u8], out_scalars: &mut [f32]) {
    if boards.len() >= 256 {
        out_rel
            .par_chunks_mut(16)
            .zip(out_low.par_chunks_mut(16))
            .zip(out_edges.par_chunks_mut(256))
            .zip(out_scalars.par_chunks_mut(3))
            .zip(boards.par_iter())
            .for_each(|((((rel, low), edges), sc), &b)| {
                extract_one(b, rel, low, edges, sc);
            });
    } else {
        for (i, &b) in boards.iter().enumerate() {
            extract_one(
                b,
                &mut out_rel[i * 16..(i + 1) * 16],
                &mut out_low[i * 16..(i + 1) * 16],
                &mut out_edges[i * 256..(i + 1) * 256],
                &mut out_scalars[i * 3..(i + 1) * 3],
            );
        }
    }
}

// ---- O(1)-Clear Board Deduplicator ----

struct BoardDedup {
    mask: usize,
    gen_id: u32,
    gens: Vec<u32>,
    keys: Vec<u64>,
    vals: Vec<u32>,
}

impl BoardDedup {
    fn new(bits: u32) -> Self {
        let cap = 1usize << bits;
        Self {
            mask: cap - 1,
            gen_id: 1,
            gens: vec![0; cap],
            keys: vec![0; cap],
            vals: vec![0; cap],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.gens.fill(0);
            self.gen_id = 1;
        }
    }

    #[inline]
    fn intern_d4(&mut self, b: Board, unique: &mut Vec<Board>) -> u32 {
        self.intern(b.canonical_d4(), unique)
    }

    #[inline]
    fn intern(&mut self, b: Board, unique: &mut Vec<Board>) -> u32 {
        if unique.len() * 2 >= self.keys.len() {
            self.grow(unique);
        }
        let k = b.0;
        let mut h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut idx = ((h ^ (h >> 27)) as usize) & self.mask;
        let g = self.gen_id;
        loop {
            if self.gens[idx] != g {
                let id = unique.len() as u32;
                unique.push(b);
                self.gens[idx] = g;
                self.keys[idx] = k;
                self.vals[idx] = id;
                return id;
            }
            if self.keys[idx] == k {
                return self.vals[idx];
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self, unique: &[Board]) {
        let new_cap = self.keys.len() * 2;
        self.mask = new_cap - 1;
        self.gen_id = 1;
        self.gens = vec![0; new_cap];
        self.keys = vec![0; new_cap];
        self.vals = vec![0; new_cap];
        for (id, &b) in unique.iter().enumerate() {
            let k = b.0;
            let mut h = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mut idx = ((h ^ (h >> 27)) as usize) & self.mask;
            while self.gens[idx] == 1 {
                idx = (idx + 1) & self.mask;
            }
            self.gens[idx] = 1;
            self.keys[idx] = k;
            self.vals[idx] = id as u32;
        }
    }
}

// ---- FrontierRing & BoardRing ----

const RL_THRESHOLDS: [u32; 16] = [
    0, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576,
    32768,
];
const RL_MAX_BUCKETS: usize = RL_THRESHOLDS.len();
const RL_BUCKET_CAP: usize = 4096;

struct FrontierRing {
    buckets: Vec<Vec<Board>>,
    cursors: Vec<usize>,
}

impl FrontierRing {
    fn new() -> Self {
        Self {
            buckets: (0..RL_MAX_BUCKETS)
                .map(|_| Vec::with_capacity(RL_BUCKET_CAP))
                .collect(),
            cursors: vec![0; RL_MAX_BUCKETS],
        }
    }

    #[inline]
    fn bucket(b: Board) -> usize {
        let s = b.tile_sum();
        let mut bk = 0;
        for (i, &thr) in RL_THRESHOLDS.iter().enumerate() {
            if s >= thr {
                bk = i;
            } else {
                break;
            }
        }
        bk
    }

    fn push(&mut self, bucket: usize, b: Board) {
        if bucket == 0 || bucket >= RL_MAX_BUCKETS {
            return;
        }
        let v = &mut self.buckets[bucket];
        if v.len() < RL_BUCKET_CAP {
            v.push(b);
        } else {
            let c = self.cursors[bucket];
            v[c] = b;
            self.cursors[bucket] = (c + 1) % RL_BUCKET_CAP;
        }
    }

    fn sample_linear(&self, rng: &mut impl Rng) -> Option<Board> {
        let mut total_w = 0usize;
        for b in 1..RL_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                total_w += b;
            }
        }
        if total_w == 0 {
            return None;
        }
        let mut pick = rng.gen_range(0..total_w);
        for b in 1..RL_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                if pick < b {
                    let buf = &self.buckets[b];
                    return Some(buf[rng.gen_range(0..buf.len())]);
                }
                pick -= b;
            }
        }
        None
    }

    fn sample_quadratic(&self, rng: &mut impl Rng) -> Option<Board> {
        let mut total_w = 0usize;
        for b in 1..RL_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                total_w += b * b;
            }
        }
        if total_w == 0 {
            return None;
        }
        let mut pick = rng.gen_range(0..total_w);
        for b in 1..RL_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                let w = b * b;
                if pick < w {
                    let buf = &self.buckets[b];
                    return Some(buf[rng.gen_range(0..buf.len())]);
                }
                pick -= w;
            }
        }
        None
    }

    fn top_bucket(&self) -> usize {
        for b in (1..RL_MAX_BUCKETS).rev() {
            if self.buckets[b].len() >= 16 {
                return b;
            }
        }
        0
    }

    fn top_threshold(&self) -> u32 {
        RL_THRESHOLDS[self.top_bucket()]
    }
}

struct BoardRing {
    items: Vec<Board>,
    cap: usize,
    cursor: usize,
}

impl BoardRing {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            cap,
            cursor: 0,
        }
    }

    #[inline]
    fn push(&mut self, b: Board) {
        if self.items.len() < self.cap {
            self.items.push(b);
        } else {
            self.items[self.cursor] = b;
            self.cursor = (self.cursor + 1) % self.cap;
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }
}

// ---- Stateful EnvPool (1-ply envs + 3-Pool Stratified Replay + FrontierRing) ----

pub struct EnvPool {
    rng: ChaCha12Rng,
    num_envs: usize,
    frontier_frac: f64,
    envs: Vec<Board>,
    env_max_bk: Vec<usize>,
    env_tail: Vec<VecDeque<Board>>,
    frontier: FrontierRing,
    replay: BoardRing,
    term_replay: BoardRing,
    high_replay: BoardRing,
    disagree_replay: BoardRing,
    hard_replay: BoardRing,
    cand_boards: Vec<Board>,
    cand_meta: Vec<(usize, u32)>,
    cand_ranges: Vec<(usize, usize, usize)>,
    total_moves: u64,
    total_episodes: u64,
}

// ---- Exact 1-Step Expectimax Target Expander (Rayon-Parallel + D4-Canonical Dedup) ----

struct ExactWorker {
    local_unique: Vec<Board>,
    local_dedup: BoardDedup,
    local_refs: Vec<(u32, u32)>,               // (local_uid, rew2)
    local_spans: Vec<(usize, f64, usize, usize)>, // (b_idx, prob, ls, le)
    global_map: Vec<u32>,
}

impl ExactWorker {
    fn new() -> Self {
        Self {
            local_unique: Vec::with_capacity(2048),
            local_dedup: BoardDedup::new(12),
            local_refs: Vec::with_capacity(4096),
            local_spans: Vec::with_capacity(1024),
            global_map: Vec::with_capacity(2048),
        }
    }
}

pub struct ExactCtx {
    bs: usize,
    workers: Vec<ExactWorker>,
    unique: Vec<Board>,
    dedup: BoardDedup,
    refs: Vec<(u32, u32)>,               // (uid, rew2)
    spans: Vec<(usize, f64, usize, usize)>, // (b_idx, prob, ls, le)
    win_unique: Vec<Board>,
    win_src_uids: Vec<u32>,
    win_dedup: BoardDedup,
    win_meta: Vec<(usize, f64, u32, u32)>, // (b_idx, prob, rew2, win_uid)
}

// ---- Lockstep Multi-Game Batched 1/2/3/4-Ply Expectimax Evaluator & Scout ----

struct Move3Node {
    rew3: u32,
    s3_start: u32,
    s3_end: u32,
    pruned_prob: f64,
    fallback_uid: u32,
}
struct Spawn3Node {
    p3: f64,
    l4_start: u32,
    l4_end: u32,
}
struct Spawn2Node {
    p2: f64,
    start: u32, // l3_start in 3-ply, m3_start in 4-ply
    end: u32,
}
struct Move2Node {
    rew2: u32,
    s2_start: u32,
    s2_end: u32,
    pruned_prob: f64,
    fallback_uid: u32,
}
struct Spawn1Node {
    r_slot: u8,
    p1: f64,
    start: u32, // leaf_start in 2-ply, m2_start in 3/4-ply
    end: u32,
}

struct GameTree {
    rng: ChaCha12Rng,
    board: Board,
    score: u32,
    moves: u32,
    alive: bool,
    from_frontier: bool,
    max_bk: usize,
    root_moves: [(Board, u32); 4],
    root_leaf_ids: [u32; 4],
    n_root: usize,
    // Per-game local tree buffers (built in parallel, mapped to global unique_leaves!)
    local_leaves: Vec<Board>,
    local_dedup: BoardDedup,
    global_map: Vec<u32>,
    leaf_refs: Vec<(u32, u32)>,
    spawn1: Vec<Spawn1Node>,
    move2: Vec<Move2Node>,
    spawn2: Vec<Spawn2Node>,
    move3: Vec<Move3Node>,
    spawn3: Vec<Spawn3Node>,
    // Scout recording buffers
    tail: VecDeque<Board>,
    scout_afters: Vec<Board>,
    scout_terms: Vec<Board>,
    scout_disagree: Vec<Board>,
    scout_frontier: Vec<(usize, Board)>,
}

pub struct EvalPool {
    mode: u8, // 1, 2, 3, 4
    min_prob: f64,
    record_scout: bool,
    games: Vec<GameTree>,
    unique_leaves: Vec<Board>,
    global_dedup: BoardDedup,
    total_evals: u64,
}

impl GameTree {
    fn new(board: Board, from_frontier: bool, seed: u64) -> Self {
        Self {
            rng: ChaCha12Rng::seed_from_u64(seed),
            board,
            score: 0,
            moves: 0,
            alive: true,
            from_frontier,
            max_bk: FrontierRing::bucket(board),
            root_moves: [(Board(0), 0); 4],
            root_leaf_ids: [0; 4],
            n_root: 0,
            local_leaves: Vec::with_capacity(512),
            local_dedup: BoardDedup::new(11),
            global_map: Vec::with_capacity(512),
            leaf_refs: Vec::with_capacity(1024),
            spawn1: Vec::with_capacity(128),
            move2: Vec::with_capacity(512),
            spawn2: Vec::with_capacity(1024),
            move3: Vec::with_capacity(1024),
            spawn3: Vec::with_capacity(2048),
            tail: VecDeque::with_capacity(14),
            scout_afters: Vec::new(),
            scout_terms: Vec::new(),
            scout_disagree: Vec::new(),
            scout_frontier: Vec::new(),
        }
    }

    fn expand(&mut self, mode: u8, min_prob: f64, record_scout: bool) {
        if !self.alive {
            return;
        }
        self.n_root = 0;
        self.local_leaves.clear();
        self.local_dedup.clear();
        self.leaf_refs.clear();
        self.spawn1.clear();
        self.move2.clear();
        self.spawn2.clear();
        self.move3.clear();
        self.spawn3.clear();

        let b = self.board;
        for dir in Direction::ALL {
            if let Some((after1, rew1)) = b.slide(dir) {
                let r_slot = self.n_root;
                self.root_moves[r_slot] = (after1, rew1);
                self.n_root += 1;

                if mode == 1 {
                    let uid = self.local_dedup.intern_d4(after1, &mut self.local_leaves);
                    self.leaf_refs.push((uid, rew1));
                    continue;
                }
                if record_scout {
                    self.root_leaf_ids[r_slot] =
                        self.local_dedup.intern_d4(after1, &mut self.local_leaves);
                }

                let mut mask1 = after1.empty_mask();
                let e1 = mask1.count_ones();
                if e1 == 0 {
                    continue;
                }
                let inv_e1 = 1.0 / (e1 as f64);
                while mask1 != 0 {
                    let pos1 = mask1.trailing_zeros() as usize;
                    mask1 &= mask1 - 1;
                    for (rank1, p1) in [(1u8, 0.9 * inv_e1), (2u8, 0.1 * inv_e1)] {
                        let child1 = after1.with_spawn(pos1, rank1);
                        if mode == 2 {
                            let ls = self.leaf_refs.len() as u32;
                            for d2 in Direction::ALL {
                                if let Some((a2, r2)) = child1.slide(d2) {
                                    let uid =
                                        self.local_dedup.intern_d4(a2, &mut self.local_leaves);
                                    self.leaf_refs.push((uid, r2));
                                }
                            }
                            let le = self.leaf_refs.len() as u32;
                            if le > ls {
                                self.spawn1.push(Spawn1Node {
                                    r_slot: r_slot as u8,
                                    p1,
                                    start: ls,
                                    end: le,
                                });
                            }
                            continue;
                        }

                        // 3-ply or 4-ply
                        let m2_start = self.move2.len() as u32;
                        for d2 in Direction::ALL {
                            if let Some((after2, rew2)) = child1.slide(d2) {
                                let s2_start = self.spawn2.len() as u32;
                                let mut pruned2 = 0.0f64;
                                let mut mask2 = after2.empty_mask();
                                let e2 = mask2.count_ones();
                                if e2 > 0 {
                                    let inv_e2 = 1.0 / (e2 as f64);
                                    let p2_two = 0.9 * inv_e2;
                                    let p2_four = 0.1 * inv_e2;
                                    if p1 * p2_two < min_prob {
                                        pruned2 = 1.0;
                                    } else {
                                        let exp2_four = p1 * p2_four >= min_prob;
                                        if !exp2_four {
                                            pruned2 = 0.1;
                                        }
                                        while mask2 != 0 {
                                            let pos2 = mask2.trailing_zeros() as usize;
                                            mask2 &= mask2 - 1;
                                            let n_r2 = if exp2_four { 2 } else { 1 };
                                            for k2 in 0..n_r2 {
                                                let (rank2, p2) = if k2 == 0 {
                                                    (1u8, p2_two)
                                                } else {
                                                    (2u8, p2_four)
                                                };
                                                let child2 = after2.with_spawn(pos2, rank2);
                                                if mode == 3 {
                                                    let l3_s = self.leaf_refs.len() as u32;
                                                    for d3 in Direction::ALL {
                                                        if let Some((a3, r3)) = child2.slide(d3) {
                                                            let uid = self.local_dedup.intern_d4(
                                                                a3,
                                                                &mut self.local_leaves,
                                                            );
                                                            self.leaf_refs.push((uid, r3));
                                                        }
                                                    }
                                                    let l3_e = self.leaf_refs.len() as u32;
                                                    if l3_e > l3_s {
                                                        self.spawn2.push(Spawn2Node {
                                                            p2,
                                                            start: l3_s,
                                                            end: l3_e,
                                                        });
                                                    }
                                                } else {
                                                    // mode == 4
                                                    let p12 = p1 * p2;
                                                    let m3_start = self.move3.len() as u32;
                                                    for d3 in Direction::ALL {
                                                        if let Some((after3, rew3)) =
                                                            child2.slide(d3)
                                                        {
                                                            let s3_start =
                                                                self.spawn3.len() as u32;
                                                            let mut pruned3 = 0.0f64;
                                                            let mut mask3 = after3.empty_mask();
                                                            let e3 = mask3.count_ones();
                                                            if e3 > 0 {
                                                                let inv_e3 = 1.0 / (e3 as f64);
                                                                let p3_two = 0.9 * inv_e3;
                                                                let p3_four = 0.1 * inv_e3;
                                                                if p12 * p3_two < min_prob {
                                                                    pruned3 = 1.0;
                                                                } else {
                                                                    let exp3_four =
                                                                        p12 * p3_four >= min_prob;
                                                                    if !exp3_four {
                                                                        pruned3 = 0.1;
                                                                    }
                                                                    while mask3 != 0 {
                                                                        let pos3 = mask3
                                                                            .trailing_zeros()
                                                                            as usize;
                                                                        mask3 &= mask3 - 1;
                                                                        let n_r3 = if exp3_four {
                                                                            2
                                                                        } else {
                                                                            1
                                                                        };
                                                                        for k3 in 0..n_r3 {
                                                                            let (rank3, p3) =
                                                                                if k3 == 0 {
                                                                                    (1u8, p3_two)
                                                                                } else {
                                                                                    (2u8, p3_four)
                                                                                };
                                                                            let child3 = after3
                                                                                .with_spawn(
                                                                                    pos3, rank3,
                                                                                );
                                                                            let l4_s = self
                                                                                .leaf_refs
                                                                                .len()
                                                                                as u32;
                                                                            for d4 in Direction::ALL
                                                                            {
                                                                                if let Some((
                                                                                    a4,
                                                                                    r4,
                                                                                )) = child3
                                                                                    .slide(d4)
                                                                                {
                                                                                    let uid = self
                                                                                        .local_dedup
                                                                                        .intern_d4(
                                                                                            a4,
                                                                                            &mut self.local_leaves,
                                                                                        );
                                                                                    self.leaf_refs
                                                                                        .push((
                                                                                            uid, r4,
                                                                                        ));
                                                                                }
                                                                            }
                                                                            let l4_e = self
                                                                                .leaf_refs
                                                                                .len()
                                                                                as u32;
                                                                            if l4_e > l4_s {
                                                                                self.spawn3.push(
                                                                                    Spawn3Node {
                                                                                        p3,
                                                                                        l4_start:
                                                                                            l4_s,
                                                                                        l4_end:
                                                                                            l4_e,
                                                                                    },
                                                                                );
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                            let fb3 = if pruned3 > 0.0 {
                                                                self.local_dedup.intern_d4(
                                                                    after3,
                                                                    &mut self.local_leaves,
                                                                )
                                                            } else {
                                                                0
                                                            };
                                                            self.move3.push(Move3Node {
                                                                rew3,
                                                                s3_start,
                                                                s3_end: self.spawn3.len() as u32,
                                                                pruned_prob: pruned3,
                                                                fallback_uid: fb3,
                                                            });
                                                        }
                                                    }
                                                    let m3_end = self.move3.len() as u32;
                                                    if m3_end > m3_start {
                                                        self.spawn2.push(Spawn2Node {
                                                            p2,
                                                            start: m3_start,
                                                            end: m3_end,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let fb2 = if pruned2 > 0.0 {
                                    self.local_dedup.intern_d4(after2, &mut self.local_leaves)
                                } else {
                                    0
                                };
                                self.move2.push(Move2Node {
                                    rew2,
                                    s2_start,
                                    s2_end: self.spawn2.len() as u32,
                                    pruned_prob: pruned2,
                                    fallback_uid: fb2,
                                });
                            }
                        }
                        let m2_end = self.move2.len() as u32;
                        if m2_end > m2_start {
                            self.spawn1.push(Spawn1Node {
                                r_slot: r_slot as u8,
                                p1,
                                start: m2_start,
                                end: m2_end,
                            });
                        }
                    }
                }
            }
        }

        if self.n_root == 0 {
            self.alive = false;
        }
    }

    fn step_with_values(&mut self, mode: u8, global_vals: &[f32], record_scout: bool) {
        if !self.alive {
            return;
        }
        let gval = |local_uid: u32| -> f64 {
            let gid = self.global_map[local_uid as usize] as usize;
            global_vals[gid] as f64
        };

        let mut root_future = [0.0f64; 4];
        match mode {
            1 => {
                for s in 0..self.n_root {
                    root_future[s] = gval(self.leaf_refs[s].0);
                }
            }
            2 => {
                for s1 in &self.spawn1 {
                    let mut best = f64::NEG_INFINITY;
                    for &(uid, r2) in &self.leaf_refs[s1.start as usize..s1.end as usize] {
                        let q = r2 as f64 + gval(uid);
                        if q > best {
                            best = q;
                        }
                    }
                    root_future[s1.r_slot as usize] += s1.p1 * best;
                }
            }
            3 => {
                for s1 in &self.spawn1 {
                    let mut best_m2 = f64::NEG_INFINITY;
                    for m2 in &self.move2[s1.start as usize..s1.end as usize] {
                        let mut v_a2 = if m2.pruned_prob > 0.0 {
                            m2.pruned_prob * gval(m2.fallback_uid)
                        } else {
                            0.0
                        };
                        for s2 in &self.spawn2[m2.s2_start as usize..m2.s2_end as usize] {
                            let mut best_l3 = f64::NEG_INFINITY;
                            for &(uid, r3) in &self.leaf_refs[s2.start as usize..s2.end as usize] {
                                let q3 = r3 as f64 + gval(uid);
                                if q3 > best_l3 {
                                    best_l3 = q3;
                                }
                            }
                            v_a2 += s2.p2 * best_l3;
                        }
                        let q2 = m2.rew2 as f64 + v_a2;
                        if q2 > best_m2 {
                            best_m2 = q2;
                        }
                    }
                    root_future[s1.r_slot as usize] += s1.p1 * best_m2;
                }
            }
            _ => {
                // mode == 4
                for s1 in &self.spawn1 {
                    let mut best_m2 = f64::NEG_INFINITY;
                    for m2 in &self.move2[s1.start as usize..s1.end as usize] {
                        let mut v_a2 = if m2.pruned_prob > 0.0 {
                            m2.pruned_prob * gval(m2.fallback_uid)
                        } else {
                            0.0
                        };
                        for s2 in &self.spawn2[m2.s2_start as usize..m2.s2_end as usize] {
                            let mut best_m3 = f64::NEG_INFINITY;
                            for m3 in &self.move3[s2.start as usize..s2.end as usize] {
                                let mut v_a3 = if m3.pruned_prob > 0.0 {
                                    m3.pruned_prob * gval(m3.fallback_uid)
                                } else {
                                    0.0
                                };
                                for s3 in &self.spawn3[m3.s3_start as usize..m3.s3_end as usize] {
                                    let mut best_l4 = f64::NEG_INFINITY;
                                    for &(uid, r4) in
                                        &self.leaf_refs[s3.l4_start as usize..s3.l4_end as usize]
                                    {
                                        let q4 = r4 as f64 + gval(uid);
                                        if q4 > best_l4 {
                                            best_l4 = q4;
                                        }
                                    }
                                    v_a3 += s3.p3 * best_l4;
                                }
                                let q3 = m3.rew3 as f64 + v_a3;
                                if q3 > best_m3 {
                                    best_m3 = q3;
                                }
                            }
                            v_a2 += s2.p2 * best_m3;
                        }
                        let q2 = m2.rew2 as f64 + v_a2;
                        if q2 > best_m2 {
                            best_m2 = q2;
                        }
                    }
                    root_future[s1.r_slot as usize] += s1.p1 * best_m2;
                }
            }
        }

        let mut best_slot = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        for s in 0..self.n_root {
            let q = self.root_moves[s].1 as f64 + root_future[s];
            if q > best_q {
                best_q = q;
                best_slot = s;
            }
        }

        let (after, reward) = self.root_moves[best_slot];
        self.score += reward;
        self.moves += 1;
        if record_scout {
            self.scout_afters.push(after);
            // Disagreement detection: whenever 1-ply greedy disagrees with 2/3-ply search,
            // record BOTH the hallucinated trap move and the undervalued correct move!
            if mode >= 2 && self.n_root >= 2 {
                let mut best_1 = 0usize;
                let mut best_q1 = f64::NEG_INFINITY;
                for s in 0..self.n_root {
                    let q1 = self.root_moves[s].1 as f64 + gval(self.root_leaf_ids[s]);
                    if q1 > best_q1 {
                        best_q1 = q1;
                        best_1 = s;
                    }
                }
                if best_1 != best_slot {
                    self.scout_disagree.push(self.root_moves[best_1].0);
                    self.scout_disagree.push(self.root_moves[best_slot].0);
                }
            }
            if self.tail.len() >= 12 {
                self.tail.pop_front();
            }
            self.tail.push_back(after);
        }

        let mut next = after;
        next.spawn(&mut self.rng);
        self.board = next;
        if next.is_terminal() {
            self.alive = false;
            if record_scout {
                while let Some(tb) = self.tail.pop_front() {
                    self.scout_terms.push(tb);
                }
            }
        } else if record_scout {
            let bk = FrontierRing::bucket(next);
            if bk > self.max_bk {
                self.scout_frontier.push((bk, next));
                self.max_bk = bk;
            } else if bk >= 10 && (self.moves % 16 == 0) {
                self.scout_frontier.push((bk, next));
            } else if bk >= 7 && (self.moves % 64 == 0) {
                self.scout_frontier.push((bk, next));
            }
        }
    }
}

// =========================================================================
// C-ABI EXPORTS
// =========================================================================

#[no_mangle]
pub unsafe extern "C" fn fast2048_init() {
    let _ = &*TABLES;
}

#[no_mangle]
pub unsafe extern "C" fn extract_features_batch(
    boards_ptr: *const u64,
    n: usize,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    if n == 0 {
        return;
    }
    let boards = slice::from_raw_parts(boards_ptr as *const Board, n);
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(boards, rel, low, edges, scalars);
}

// ---- EnvPool C-ABI ----

#[no_mangle]
pub unsafe extern "C" fn env_pool_new(
    num_envs: usize,
    replay_cap: usize,
    term_cap: usize,
    high_cap: usize,
    frontier_frac: f64,
    seed: u64,
) -> *mut EnvPool {
    let _ = &*TABLES;
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let envs: Vec<Board> = (0..num_envs).map(|_| Board::new(&mut rng)).collect();
    let env_max_bk: Vec<usize> = envs.iter().map(|&b| FrontierRing::bucket(b)).collect();
    let env_tail: Vec<VecDeque<Board>> = (0..num_envs)
        .map(|_| VecDeque::with_capacity(14))
        .collect();
    Box::into_raw(Box::new(EnvPool {
        rng,
        num_envs,
        frontier_frac,
        envs,
        env_max_bk,
        env_tail,
        frontier: FrontierRing::new(),
        replay: BoardRing::new(replay_cap),
        term_replay: BoardRing::new(term_cap),
        high_replay: BoardRing::new(high_cap),
        disagree_replay: BoardRing::new(60_000),
        hard_replay: BoardRing::new(60_000),
        cand_boards: Vec::with_capacity(num_envs * 4),
        cand_meta: Vec::with_capacity(num_envs * 4),
        cand_ranges: Vec::with_capacity(num_envs),
        total_moves: 0,
        total_episodes: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_free(pool: *mut EnvPool) {
    if !pool.is_null() {
        drop(Box::from_raw(pool));
    }
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_propose(pool: *mut EnvPool) -> usize {
    let p = &mut *pool;
    p.cand_boards.clear();
    p.cand_meta.clear();
    p.cand_ranges.clear();
    for e in 0..p.num_envs {
        let b = p.envs[e];
        let start = p.cand_boards.len();
        for dir in Direction::ALL {
            if let Some((after, rew)) = b.slide(dir) {
                p.cand_boards.push(after);
                p.cand_meta.push((e, rew));
            }
        }
        let end = p.cand_boards.len();
        if end == start {
            while let Some(tb) = p.env_tail[e].pop_front() {
                p.term_replay.push(tb);
            }
            p.total_episodes += 1;
            let nb = if p.frontier_frac > 0.0 && p.rng.gen_bool(p.frontier_frac) {
                p.frontier
                    .sample_linear(&mut p.rng)
                    .unwrap_or_else(|| Board::new(&mut p.rng))
            } else {
                Board::new(&mut p.rng)
            };
            p.envs[e] = nb;
            p.env_max_bk[e] = FrontierRing::bucket(nb);
        } else {
            p.cand_ranges.push((e, start, end));
        }
    }
    p.cand_boards.len()
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_extract_cands(
    pool: *const EnvPool,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    let p = &*pool;
    let n = p.cand_boards.len();
    if n == 0 {
        return;
    }
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(&p.cand_boards, rel, low, edges, scalars);
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_step(
    pool: *mut EnvPool,
    cand_vals_ptr: *const f32,
    gamma: f32,
    epsilon: f64,
) {
    let p = &mut *pool;
    let n = p.cand_boards.len();
    if n == 0 {
        return;
    }
    let vals = slice::from_raw_parts(cand_vals_ptr, n);
    let high_min_bk = p.frontier.top_bucket().saturating_sub(3).max(6);

    for &(e, start, end) in &p.cand_ranges {
        let mut best_i = start;
        let mut best_q = f32::NEG_INFINITY;
        for i in start..end {
            let q = p.cand_meta[i].1 as f32 + gamma * vals[i];
            if q > best_q {
                best_q = q;
                best_i = i;
            }
        }
        let chosen = if epsilon > 0.0 && p.rng.gen_bool(epsilon) {
            p.rng.gen_range(start..end)
        } else {
            best_i
        };
        let after = p.cand_boards[chosen];
        p.replay.push(after);
        // Off-policy sibling grounding: also train on rejected legal sibling moves so
        // 2-ply/3-ply Expectimax never hallucinates high V on OOD blunder states!
        if end - start > 1 && (p.total_moves & 3) == 0 {
            let mut alt = p.rng.gen_range(start..end);
            if alt == chosen {
                alt = if alt + 1 < end { alt + 1 } else { start };
            }
            p.replay.push(p.cand_boards[alt]);
        }
        if p.env_tail[e].len() >= 12 {
            p.env_tail[e].pop_front();
        }
        p.env_tail[e].push_back(after);
        if FrontierRing::bucket(after) >= high_min_bk {
            p.high_replay.push(after);
        }

        let mut next = after;
        next.spawn(&mut p.rng);
        p.total_moves += 1;

        if next.is_terminal() {
            while let Some(tb) = p.env_tail[e].pop_front() {
                p.term_replay.push(tb);
            }
            p.total_episodes += 1;
            let nb = if p.frontier_frac > 0.0 && p.rng.gen_bool(p.frontier_frac) {
                p.frontier
                    .sample_linear(&mut p.rng)
                    .unwrap_or_else(|| Board::new(&mut p.rng))
            } else {
                Board::new(&mut p.rng)
            };
            p.envs[e] = nb;
            p.env_max_bk[e] = FrontierRing::bucket(nb);
        } else {
            if p.frontier_frac > 0.0 {
                let bk = FrontierRing::bucket(next);
                if bk > p.env_max_bk[e] {
                    p.frontier.push(bk, next);
                    p.env_max_bk[e] = bk;
                }
            }
            p.envs[e] = next;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_push_hard(
    pool: *mut EnvPool,
    boards_ptr: *const u64,
    n: usize,
) {
    let p = &mut *pool;
    if n == 0 {
        return;
    }
    let bs = slice::from_raw_parts(boards_ptr as *const Board, n);
    for &b in bs {
        p.hard_replay.push(b);
    }
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_sample_batch(
    pool: *mut EnvPool,
    bs: usize,
    out_afters: *mut u64,
) -> usize {
    let p = &mut *pool;
    if p.replay.len() == 0 {
        return 0;
    }
    let out = slice::from_raw_parts_mut(out_afters, bs);
    // Stratified Replay:
    // - With hard_replay disabled (v4.2): 25% term + 20% high + 10% disagree + 45% uniform
    // - With hard_replay enabled (v4.1):  20% term + 20% high + 10% disagree + 10% hard + 40% uniform
    let n_hard = if p.hard_replay.len() >= 2048 { bs / 10 } else { 0 };
    let n_term = if p.term_replay.len() >= 2048 {
        if n_hard > 0 { bs / 5 } else { bs / 4 }
    } else {
        0
    };
    let n_high = if p.high_replay.len() >= 2048 { bs / 5 } else { 0 };
    let n_dis = if p.disagree_replay.len() >= 2048 { bs / 10 } else { 0 };
    let c1 = n_term;
    let c2 = c1 + n_high;
    let c3 = c2 + n_dis;
    let c4 = c3 + n_hard;
    for idx in 0..bs {
        let b = if idx < c1 {
            p.term_replay.items[p.rng.gen_range(0..p.term_replay.len())]
        } else if idx < c2 {
            p.high_replay.items[p.rng.gen_range(0..p.high_replay.len())]
        } else if idx < c3 {
            p.disagree_replay.items[p.rng.gen_range(0..p.disagree_replay.len())]
        } else if idx < c4 {
            p.hard_replay.items[p.rng.gen_range(0..p.hard_replay.len())]
        } else {
            p.replay.items[p.rng.gen_range(0..p.replay.len())]
        };
        out[idx] = b.0;
    }
    bs
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_sample_scout_starts(
    pool: *mut EnvPool,
    n_games: usize,
    out_boards: *mut u64,
    out_is_frontier: *mut u8,
) {
    let p = &mut *pool;
    let boards = slice::from_raw_parts_mut(out_boards, n_games);
    let is_fr = slice::from_raw_parts_mut(out_is_frontier, n_games);
    for i in 0..n_games {
        if i % 2 == 1 {
            if let Some(fb) = p.frontier.sample_quadratic(&mut p.rng) {
                boards[i] = fb.0;
                is_fr[i] = 1;
                continue;
            }
        }
        boards[i] = Board::new(&mut p.rng).0;
        is_fr[i] = 0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_info(pool: *const EnvPool, out_6: *mut u64) {
    let p = &*pool;
    let out = slice::from_raw_parts_mut(out_6, 6);
    out[0] = p.replay.len() as u64;
    out[1] = p.term_replay.len() as u64;
    out[2] = p.high_replay.len() as u64;
    out[3] = p.frontier.top_threshold() as u64;
    out[4] = p.total_moves;
    out[5] = p.total_episodes;
}

#[no_mangle]
pub unsafe extern "C" fn env_pool_extra_info(pool: *const EnvPool, out_2: *mut u64) {
    let p = &*pool;
    let out = slice::from_raw_parts_mut(out_2, 2);
    out[0] = p.disagree_replay.len() as u64;
    out[1] = p.hard_replay.len() as u64;
}

// ---- ExactCtx C-ABI ----

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_new() -> *mut ExactCtx {
    let _ = &*TABLES;
    let n_workers = rayon::current_num_threads().min(16).max(1);
    let workers = (0..n_workers).map(|_| ExactWorker::new()).collect();
    Box::into_raw(Box::new(ExactCtx {
        bs: 0,
        workers,
        unique: Vec::with_capacity(16384),
        dedup: BoardDedup::new(15),
        refs: Vec::with_capacity(32768),
        spans: Vec::with_capacity(8192),
        win_unique: Vec::with_capacity(8192),
        win_src_uids: Vec::with_capacity(8192),
        win_dedup: BoardDedup::new(14),
        win_meta: Vec::with_capacity(8192),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_free(ctx: *mut ExactCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_expand(
    ctx: *mut ExactCtx,
    afters_ptr: *const u64,
    bs: usize,
) -> usize {
    let c = &mut *ctx;
    let afters = slice::from_raw_parts(afters_ptr as *const Board, bs);
    c.bs = bs;
    c.unique.clear();
    c.dedup.clear();
    c.refs.clear();
    c.spans.clear();

    let nw = c.workers.len();
    let chunk = (bs + nw - 1) / nw;

    // Step 1: Parallel expansion + per-worker D4-canonical deduplication across CPU cores!
    c.workers
        .par_iter_mut()
        .enumerate()
        .for_each(|(w_idx, w)| {
            w.local_unique.clear();
            w.local_dedup.clear();
            w.local_refs.clear();
            w.local_spans.clear();

            let start = w_idx * chunk;
            if start >= bs {
                return;
            }
            let end = (start + chunk).min(bs);
            for idx in start..end {
                let after = afters[idx];
                let mut mask = after.empty_mask();
                let empty = mask.count_ones();
                if empty == 0 {
                    continue;
                }
                let inv_e = 1.0 / (empty as f64);
                while mask != 0 {
                    let pos = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    for (rank, prob) in [(1u8, 0.9 * inv_e), (2u8, 0.1 * inv_e)] {
                        let child = after.with_spawn(pos, rank);
                        let ls = w.local_refs.len();
                        for d2 in Direction::ALL {
                            if let Some((a2, r2)) = child.slide(d2) {
                                let uid = w.local_dedup.intern_d4(a2, &mut w.local_unique);
                                w.local_refs.push((uid, r2));
                            }
                        }
                        let le = w.local_refs.len();
                        if le > ls {
                            w.local_spans.push((idx, prob, ls, le));
                        }
                    }
                }
            }
        });

    // Step 2: Fast sequential merge of pre-canonicalized unique boards into global table.
    for w in &mut c.workers {
        if w.local_unique.is_empty() {
            continue;
        }
        w.global_map.clear();
        w.global_map.reserve(w.local_unique.len());
        for &b in &w.local_unique {
            let gid = c.dedup.intern(b, &mut c.unique);
            w.global_map.push(gid);
        }
        let base_ref = c.refs.len();
        for &(luid, r2) in &w.local_refs {
            c.refs.push((w.global_map[luid as usize], r2));
        }
        for &(b_idx, prob, ls, le) in &w.local_spans {
            c.spans.push((b_idx, prob, base_ref + ls, base_ref + le));
        }
    }
    c.unique.len()
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_extract_unique(
    ctx: *const ExactCtx,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    let c = &*ctx;
    let n = c.unique.len();
    if n == 0 {
        return;
    }
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(&c.unique, rel, low, edges, scalars);
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_select_winners(
    ctx: *mut ExactCtx,
    unique_vals_m: *const f32,
    gamma: f64,
) -> usize {
    let c = &mut *ctx;
    let vm = slice::from_raw_parts(unique_vals_m, c.unique.len());
    c.win_unique.clear();
    c.win_src_uids.clear();
    c.win_dedup.clear();
    c.win_meta.clear();

    for &(b_idx, prob, ls, le) in &c.spans {
        let mut best_q = f64::NEG_INFINITY;
        let mut best_uid = 0u32;
        let mut best_r2 = 0u32;
        for &(uid, r2) in &c.refs[ls..le] {
            let q = r2 as f64 + gamma * (vm[uid as usize] as f64);
            if q > best_q {
                best_q = q;
                best_uid = uid;
                best_r2 = r2;
            }
        }
        let prev_len = c.win_unique.len();
        let wid = c.win_dedup.intern(c.unique[best_uid as usize], &mut c.win_unique);
        if c.win_unique.len() > prev_len {
            c.win_src_uids.push(best_uid);
        }
        c.win_meta.push((b_idx, prob, best_r2, wid));
    }
    c.win_unique.len()
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_copy_win_uids(ctx: *const ExactCtx, out_uids: *mut u32) {
    let c = &*ctx;
    if !c.win_src_uids.is_empty() {
        std::ptr::copy_nonoverlapping(c.win_src_uids.as_ptr(), out_uids, c.win_src_uids.len());
    }
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_extract_winners(
    ctx: *const ExactCtx,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    let c = &*ctx;
    let n = c.win_unique.len();
    if n == 0 {
        return;
    }
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(&c.win_unique, rel, low, edges, scalars);
}

#[no_mangle]
pub unsafe extern "C" fn exact_ctx_reduce(
    ctx: *const ExactCtx,
    win_vals_t: *const f32,
    gamma: f64,
    out_targets: *mut f32,
) {
    let c = &*ctx;
    let vt = slice::from_raw_parts(win_vals_t, c.win_unique.len());
    let out = slice::from_raw_parts_mut(out_targets, c.bs);
    out.fill(0.0);
    for &(b_idx, prob, r2, wid) in &c.win_meta {
        let v_boot = (vt[wid as usize] as f64).max(0.0);
        let q = (r2 as f64 + gamma * v_boot).max(0.0);
        out[b_idx] += (prob * q) as f32;
    }
}

// ---- Crunch-Only Exact 2-Step Expectimax Target C-ABI (empty <= max_empty) ----

pub struct CrunchCtx {
    bs: usize,
    unique: Vec<Board>,
    dedup: BoardDedup,
    roots: Vec<(usize, u32, u32)>,            // (b_idx, s1_start, s1_end)
    s1: Vec<(f64, u32, u32)>,                 // (p1, m1_start, m1_end)
    m1: Vec<(u32, u32, u32, f64, u32)>,       // (r1, s2_start, s2_end, pruned_prob, fallback_uid)
    s2: Vec<(f64, u32, u32)>,                 // (p2, l2_start, l2_end)
    l2: Vec<(u32, u32)>,                      // (uid, r2)
}

#[no_mangle]
pub unsafe extern "C" fn crunch_ctx_new() -> *mut CrunchCtx {
    let _ = &*TABLES;
    Box::into_raw(Box::new(CrunchCtx {
        bs: 0,
        unique: Vec::with_capacity(8192),
        dedup: BoardDedup::new(14),
        roots: Vec::with_capacity(128),
        s1: Vec::with_capacity(512),
        m1: Vec::with_capacity(2048),
        s2: Vec::with_capacity(8192),
        l2: Vec::with_capacity(16384),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn crunch_ctx_free(ctx: *mut CrunchCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

#[no_mangle]
pub unsafe extern "C" fn crunch_ctx_expand(
    ctx: *mut CrunchCtx,
    afters_ptr: *const u64,
    bs: usize,
    max_empty: u32,
    min_prob: f64,
) -> usize {
    let c = &mut *ctx;
    let afters = slice::from_raw_parts(afters_ptr as *const Board, bs);
    c.bs = bs;
    c.unique.clear();
    c.dedup.clear();
    c.roots.clear();
    c.s1.clear();
    c.m1.clear();
    c.s2.clear();
    c.l2.clear();

    if max_empty == 0 {
        return 0;
    }

    for (b_idx, &after) in afters.iter().enumerate() {
        let mut mask1 = after.empty_mask();
        let e1 = mask1.count_ones();
        if e1 == 0 || e1 > max_empty {
            continue;
        }
        let s1_start = c.s1.len() as u32;
        let inv_e1 = 1.0 / (e1 as f64);
        while mask1 != 0 {
            let pos1 = mask1.trailing_zeros() as usize;
            mask1 &= mask1 - 1;
            for (rank1, p1) in [(1u8, 0.9 * inv_e1), (2u8, 0.1 * inv_e1)] {
                let child1 = after.with_spawn(pos1, rank1);
                let m1_start = c.m1.len() as u32;
                for d1 in Direction::ALL {
                    if let Some((a1, r1)) = child1.slide(d1) {
                        let mut mask2 = a1.empty_mask();
                        let e2 = mask2.count_ones();
                        let s2_start = c.s2.len() as u32;
                        let mut pruned_prob = 0.0f64;
                        let mut fallback_uid = u32::MAX;
                        if e2 > 0 {
                            let inv_e2 = 1.0 / (e2 as f64);
                            while mask2 != 0 {
                                let pos2 = mask2.trailing_zeros() as usize;
                                mask2 &= mask2 - 1;
                                for (rank2, p2) in [(1u8, 0.9 * inv_e2), (2u8, 0.1 * inv_e2)] {
                                    if p1 * p2 >= min_prob {
                                        let child2 = a1.with_spawn(pos2, rank2);
                                        let l2_start = c.l2.len() as u32;
                                        for d2 in Direction::ALL {
                                            if let Some((a2, r2)) = child2.slide(d2) {
                                                let uid = c.dedup.intern_d4(a2, &mut c.unique);
                                                c.l2.push((uid, r2));
                                            }
                                        }
                                        let l2_end = c.l2.len() as u32;
                                        if l2_end > l2_start {
                                            c.s2.push((p2, l2_start, l2_end));
                                        }
                                    } else {
                                        pruned_prob += p2;
                                    }
                                }
                            }
                            if pruned_prob > 0.0 {
                                fallback_uid = c.dedup.intern_d4(a1, &mut c.unique);
                            }
                        }
                        let s2_end = c.s2.len() as u32;
                        c.m1.push((r1, s2_start, s2_end, pruned_prob, fallback_uid));
                    }
                }
                let m1_end = c.m1.len() as u32;
                if m1_end > m1_start {
                    c.s1.push((p1, m1_start, m1_end));
                }
            }
        }
        let s1_end = c.s1.len() as u32;
        c.roots.push((b_idx, s1_start, s1_end));
    }
    c.unique.len()
}

#[no_mangle]
pub unsafe extern "C" fn crunch_ctx_extract_unique(
    ctx: *const CrunchCtx,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    let c = &*ctx;
    let n = c.unique.len();
    if n == 0 {
        return;
    }
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(&c.unique, rel, low, edges, scalars);
}

#[no_mangle]
pub unsafe extern "C" fn crunch_ctx_reduce(
    ctx: *const CrunchCtx,
    vals_t: *const f32,
    gamma: f64,
    out_targets: *mut f32,
) {
    let c = &*ctx;
    let vt = slice::from_raw_parts(vals_t, c.unique.len());
    let out = slice::from_raw_parts_mut(out_targets, c.bs);
    for &(b_idx, s1_s, s1_e) in &c.roots {
        let mut total = 0.0f64;
        for &(p1, m1_s, m1_e) in &c.s1[s1_s as usize..s1_e as usize] {
            let mut best1 = 0.0f64;
            for &(r1, s2_s, s2_e, pruned_prob, fb_uid) in &c.m1[m1_s as usize..m1_e as usize] {
                let mut ev2 = 0.0f64;
                for &(p2, l2_s, l2_e) in &c.s2[s2_s as usize..s2_e as usize] {
                    let mut best2 = 0.0f64;
                    for &(uid, r2) in &c.l2[l2_s as usize..l2_e as usize] {
                        let v2 = (vt[uid as usize] as f64).max(0.0);
                        let q2 = r2 as f64 + gamma * v2;
                        if q2 > best2 {
                            best2 = q2;
                        }
                    }
                    ev2 += p2 * best2;
                }
                if pruned_prob > 0.0 && fb_uid != u32::MAX {
                    ev2 += pruned_prob * (vt[fb_uid as usize] as f64).max(0.0);
                }
                let q1 = r1 as f64 + gamma * ev2;
                if q1 > best1 {
                    best1 = q1;
                }
            }
            total += p1 * best1;
        }
        out[b_idx] = total as f32;
    }
}

// ---- EvalPool C-ABI (Lockstep Batched GPU 1/2/3/4-Ply & Scouts) ----

#[no_mangle]
pub unsafe extern "C" fn eval_pool_new(
    num_games: usize,
    mode: u8,
    min_prob: f64,
    base_seed: u64,
    start_boards_ptr: *const u64,
    start_is_fr_ptr: *const u8,
    record_scout: u8,
) -> *mut EvalPool {
    let _ = &*TABLES;
    let games: Vec<GameTree> = (0..num_games)
        .map(|g| {
            let s = base_seed.wrapping_add(g as u64);
            if !start_boards_ptr.is_null() {
                let b = Board(*start_boards_ptr.add(g));
                let fr = if !start_is_fr_ptr.is_null() {
                    *start_is_fr_ptr.add(g) != 0
                } else {
                    false
                };
                GameTree::new(b, fr, s)
            } else {
                let mut rng = ChaCha12Rng::seed_from_u64(s);
                let b = Board::new(&mut rng);
                let mut gt = GameTree::new(b, false, s);
                gt.rng = rng;
                gt
            }
        })
        .collect();
    Box::into_raw(Box::new(EvalPool {
        mode,
        min_prob,
        record_scout: record_scout != 0,
        games,
        unique_leaves: Vec::with_capacity(32768),
        global_dedup: BoardDedup::new(16),
        total_evals: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_free(ep: *mut EvalPool) {
    if !ep.is_null() {
        drop(Box::from_raw(ep));
    }
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_expand(ep: *mut EvalPool) -> usize {
    let e = &mut *ep;
    let mode = e.mode;
    let min_prob = e.min_prob;
    let rec = e.record_scout;
    e.games.par_iter_mut().for_each(|gt| {
        gt.expand(mode, min_prob, rec);
    });

    e.unique_leaves.clear();
    e.global_dedup.clear();
    for gt in &mut e.games {
        if !gt.alive {
            continue;
        }
        gt.global_map.clear();
        gt.global_map.reserve(gt.local_leaves.len());
        for &lb in &gt.local_leaves {
            let gid = e.global_dedup.intern(lb, &mut e.unique_leaves);
            gt.global_map.push(gid);
        }
    }
    e.total_evals += e.unique_leaves.len() as u64;
    e.unique_leaves.len()
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_extract_leaves(
    ep: *const EvalPool,
    out_rel: *mut u8,
    out_low: *mut u8,
    out_edges: *mut u8,
    out_scalars: *mut f32,
) {
    let e = &*ep;
    let n = e.unique_leaves.len();
    if n == 0 {
        return;
    }
    let rel = slice::from_raw_parts_mut(out_rel, n * 16);
    let low = slice::from_raw_parts_mut(out_low, n * 16);
    let edges = slice::from_raw_parts_mut(out_edges, n * 256);
    let scalars = slice::from_raw_parts_mut(out_scalars, n * 3);
    extract_slice_par(&e.unique_leaves, rel, low, edges, scalars);
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_step(ep: *mut EvalPool, leaf_vals_ptr: *const f32) -> usize {
    let e = &mut *ep;
    let vals = slice::from_raw_parts(leaf_vals_ptr, e.unique_leaves.len());
    let mode = e.mode;
    let rec = e.record_scout;
    e.games.par_iter_mut().for_each(|gt| {
        gt.step_with_values(mode, vals, rec);
    });
    e.games.iter().filter(|gt| gt.alive).count()
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_summary(
    ep: *const EvalPool,
    out_scores: *mut u32,
    out_moves: *mut u32,
    out_max_tiles: *mut u32,
    out_from_frontier: *mut u8,
    out_total_evals: *mut u64,
) {
    let e = &*ep;
    let n = e.games.len();
    let scores = slice::from_raw_parts_mut(out_scores, n);
    let moves = slice::from_raw_parts_mut(out_moves, n);
    let mtiles = slice::from_raw_parts_mut(out_max_tiles, n);
    let fr = slice::from_raw_parts_mut(out_from_frontier, n);
    for (i, gt) in e.games.iter().enumerate() {
        scores[i] = gt.score;
        moves[i] = gt.moves;
        mtiles[i] = gt.board.max_tile();
        fr[i] = if gt.from_frontier { 1 } else { 0 };
    }
    *out_total_evals = e.total_evals;
}

#[no_mangle]
pub unsafe extern "C" fn eval_pool_drain_to_env(
    ep: *mut EvalPool,
    pool: *mut EnvPool,
    out_stats_3: *mut u64, // [moves_added, frontier_adds, fresh_score_avg]
) {
    let e = &mut *ep;
    let p = &mut *pool;
    let mut s_moves = 0u64;
    let mut s_fr = 0u64;
    let mut fresh_sum = 0u64;
    let mut fresh_cnt = 0u64;
    for gt in &mut e.games {
        s_moves += gt.moves as u64;
        p.total_moves += gt.moves as u64;
        p.total_episodes += 1;
        if !gt.from_frontier {
            fresh_sum += gt.score as u64;
            fresh_cnt += 1;
        }
        for &(bk, bd) in &gt.scout_frontier {
            p.frontier.push(bk, bd);
            s_fr += 1;
        }
        let high_min_bk = p.frontier.top_bucket().saturating_sub(3).max(6);
        for &a in &gt.scout_afters {
            p.replay.push(a);
            if FrontierRing::bucket(a) >= high_min_bk {
                p.high_replay.push(a);
            }
        }
        for &tb in &gt.scout_terms {
            p.term_replay.push(tb);
        }
        for &db in &gt.scout_disagree {
            p.disagree_replay.push(db);
        }
    }
    let out = slice::from_raw_parts_mut(out_stats_3, 3);
    out[0] = s_moves;
    out[1] = s_fr;
    out[2] = if fresh_cnt > 0 { fresh_sum / fresh_cnt } else { 0 };
}
