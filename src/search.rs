//! Pluggable afterstate evaluator trait and fast Expectimax searcher.

use crate::engine::{Board, Direction};

/// Any value model (N-tuple, multi-stage table, neural net, hybrid) implements this trait.
pub trait AfterstateEvaluator: Sync {
    /// Predicts expected future score starting from a post-slide, pre-spawn `afterstate`.
    fn evaluate(&self, afterstate: Board) -> f32;
}

#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    /// Search depth in player moves (1 = 1-ply greedy, 2 = 2-ply expectimax, 3 = 3-ply, ...).
    pub depth: u8,
    /// Cumulative spawn probability cutoff. 0.0 means exact unpruned expectimax.
    pub min_prob: f64,
    /// Log2 size of direct-mapped transposition table (0 disables caching).
    pub cache_bits: u8,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            depth: 1,
            min_prob: 0.0,
            cache_bits: 18, // 262,144 entries (~4 MB per worker)
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CacheEntry {
    /// Packed board bits (0 denotes empty slot, valid afterstates are always non-zero).
    board: u64,
    value: f32,
    depth: u8,
    /// Minimum cumulative probability at which this entry was computed (`f32::INFINITY` if exact).
    computed_prob: f32,
}

pub struct ExpectimaxSearcher {
    cfg: SearchConfig,
    cache: Vec<CacheEntry>,
    mask: usize,
    pub eval_calls: u64,
}

impl ExpectimaxSearcher {
    pub fn new(cfg: SearchConfig) -> Self {
        let (cache, mask) = if cfg.depth > 1 && cfg.cache_bits > 0 {
            let size = 1usize << cfg.cache_bits;
            (vec![CacheEntry::default(); size], size - 1)
        } else {
            (Vec::new(), 0)
        };
        Self {
            cfg,
            cache,
            mask,
            eval_calls: 0,
        }
    }

    pub fn clear_cache(&mut self) {
        for e in &mut self.cache {
            e.board = 0;
        }
    }

    #[inline(always)]
    fn cache_index(&self, board: u64, rem_depth: u8) -> usize {
        let mut h = board ^ ((rem_depth as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((h ^ (h >> 31)) as usize) & self.mask
    }

    /// Selects the best legal move `(direction, afterstate, merge_reward, q_value)`.
    pub fn select_move<E: AfterstateEvaluator + ?Sized>(
        &mut self,
        board: Board,
        eval: &E,
    ) -> Option<(Direction, Board, u32, f64)> {
        let depth = self.cfg.depth.max(1);
        let mut best: Option<(Direction, Board, u32, f64)> = None;

        for dir in Direction::ALL {
            if let Some((after, reward)) = board.slide(dir) {
                let future = if depth == 1 {
                    self.eval_calls += 1;
                    eval.evaluate(after) as f64
                } else {
                    self.expect_chance(after, depth - 1, 1.0, eval)
                };
                let q = reward as f64 + future;
                if best.is_none_or(|(_, _, _, bq)| q > bq) {
                    best = Some((dir, after, reward, q));
                }
            }
        }
        best
    }

    /// Evaluates the expected future score from a post-slide `afterstate` with `rem_depth` player moves remaining.
    pub fn expect_chance<E: AfterstateEvaluator + ?Sized>(
        &mut self,
        afterstate: Board,
        rem_depth: u8,
        cum_prob: f64,
        eval: &E,
    ) -> f64 {
        if rem_depth == 0 || (self.cfg.min_prob > 0.0 && cum_prob < self.cfg.min_prob) {
            self.eval_calls += 1;
            return eval.evaluate(afterstate) as f64;
        }

        let use_cache = !self.cache.is_empty();
        let slot = if use_cache {
            let idx = self.cache_index(afterstate.0, rem_depth);
            let entry = self.cache[idx];
            if entry.board == afterstate.0
                && entry.depth == rem_depth
                && (self.cfg.min_prob == 0.0 || entry.computed_prob >= cum_prob as f32)
            {
                return entry.value as f64;
            }
            idx
        } else {
            0
        };

        let empty_mask = afterstate.empty_mask();
        let empty = empty_mask.count_ones();
        if empty == 0 {
            return 0.0;
        }
        let inv_empty = 1.0 / (empty as f64);
        let p2 = 0.9 * inv_empty;
        let p4 = 0.1 * inv_empty;

        let mut expected = 0.0f64;
        let mut mask = empty_mask;
        while mask != 0 {
            let pos = mask.trailing_zeros() as usize;
            mask &= mask - 1;

            let b2 = afterstate.with_spawn(pos, 1);
            let v2 = self.max_player(b2, rem_depth, cum_prob * p2, eval);
            expected += p2 * v2;

            let b4 = afterstate.with_spawn(pos, 2);
            let v4 = self.max_player(b4, rem_depth, cum_prob * p4, eval);
            expected += p4 * v4;
        }

        if use_cache {
            let computed_prob = if self.cfg.min_prob == 0.0 {
                f32::INFINITY
            } else {
                cum_prob as f32
            };
            self.cache[slot] = CacheEntry {
                board: afterstate.0,
                value: expected as f32,
                depth: rem_depth,
                computed_prob,
            };
        }

        expected
    }

    #[inline]
    fn max_player<E: AfterstateEvaluator + ?Sized>(
        &mut self,
        board: Board,
        rem_depth: u8,
        cum_prob: f64,
        eval: &E,
    ) -> f64 {
        let mut best = f64::NEG_INFINITY;
        let mut any = false;
        let next_rem = rem_depth - 1;

        for dir in Direction::ALL {
            if let Some((after, reward)) = board.slide(dir) {
                any = true;
                let future = if next_rem == 0
                    || (self.cfg.min_prob > 0.0 && cum_prob < self.cfg.min_prob)
                {
                    self.eval_calls += 1;
                    eval.evaluate(after) as f64
                } else {
                    self.expect_chance(after, next_rem, cum_prob, eval)
                };
                let q = reward as f64 + future;
                if q > best {
                    best = q;
                }
            }
        }

        if any { best } else { 0.0 }
    }
}
