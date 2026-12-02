//! Batched evaluation, Zero-Shot Scale Transfer test, and From-Scratch RL trainer for `RelNet`.

use crate::engine::{Board, Direction};
use crate::eval::EvalSummary;
use crate::ntuple::NTupleModel;
use crate::relnet::{
    AdamW, ForwardCache, ParallelBatchTrainer, RelNet, RelNetConfig, RelNetGrads,
};
use crate::search::AfterstateEvaluator;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ---- Fast Batched 1-ply & 2-ply Evaluator for Neural Models ----

/// Evaluates `num_games` at 1-ply using synchronous batched matrix-multiply inference.
pub fn eval_relnet_1ply(model: &RelNet, num_games: usize, base_seed: u64) -> EvalSummary {
    let t0 = Instant::now();
    let mut rngs: Vec<ChaCha12Rng> = (0..num_games)
        .map(|i| ChaCha12Rng::seed_from_u64(base_seed + i as u64))
        .collect();
    let mut boards: Vec<Board> = rngs.iter_mut().map(Board::new).collect();
    let mut scores = vec![0u32; num_games];
    let mut moves = vec![0u32; num_games];
    let mut alive: Vec<usize> = (0..num_games).collect();

    let mut cand_boards = Vec::with_capacity(num_games * 4);
    let mut cand_meta: Vec<(usize, u32)> = Vec::with_capacity(num_games * 4); // (game_idx, reward)
    let mut game_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(num_games);
    let mut cache = ForwardCache::new(model.cfg, num_games * 4);
    let mut total_evals = 0u64;

    while !alive.is_empty() {
        cand_boards.clear();
        cand_meta.clear();
        game_ranges.clear();

        for &g in &alive {
            let b = boards[g];
            let start = cand_boards.len();
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    cand_boards.push(after);
                    cand_meta.push((g, reward));
                }
            }
            let end = cand_boards.len();
            if end > start {
                game_ranges.push((g, start, end));
            }
        }

        if cand_boards.is_empty() {
            break;
        }

        total_evals += cand_boards.len() as u64;
        model.forward_into_cache(&cand_boards, &mut cache);

        alive.clear();
        for &(g, start, end) in &game_ranges {
            let mut best_i = start;
            let mut best_q = f32::NEG_INFINITY;
            for i in start..end {
                let q = cand_meta[i].1 as f32 + cache.values[i];
                if q > best_q {
                    best_q = q;
                    best_i = i;
                }
            }
            let mut next = cand_boards[best_i];
            scores[g] += cand_meta[best_i].1;
            moves[g] += 1;
            next.spawn(&mut rngs[g]);
            boards[g] = next;
            alive.push(g);
        }
    }

    summarize_results(&boards, &scores, &moves, total_evals, t0.elapsed().as_secs_f64())
}

// ---- O(1)-Clear Board Deduplicator for Batched 2-Ply / 3-Ply Expectimax ----

/// Tiny generation-stamped open-addressed hash table mapping `Board(u64)` -> unique leaf index.
/// Clearing takes O(1) (increment `gen_id`), avoiding heap allocations and memset per move.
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
    fn intern(&mut self, b: Board, unique: &mut Vec<Board>) -> u32 {
        if unique.len() * 2 >= self.keys.len() {
            self.grow(unique);
        }
        let k = b.0;
        // SplitMix64 finalizer hash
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

/// Evaluates `num_games` at exact 2-ply Expectimax using Rayon-parallel games with deduplicated
/// cache-resident sequential leaf inference!
pub fn eval_relnet_2ply(model: &RelNet, num_games: usize, base_seed: u64) -> EvalSummary {
    let t0 = Instant::now();
    let per_game: Vec<(Board, u32, u32, u64)> = (0..num_games)
        .into_par_iter()
        .map(|g| {
            let mut rng = ChaCha12Rng::seed_from_u64(base_seed + g as u64);
            let mut b = Board::new(&mut rng);
            let mut score = 0u32;
            let mut mv = 0u32;
            let mut evals = 0u64;

            let mut unique_leaves: Vec<Board> = Vec::with_capacity(512);
            let mut dedup = BoardDedup::new(11); // 2048 slots
            let mut leaf_refs: Vec<(u32, u32)> = Vec::with_capacity(512); // (unique_id, reward)
            let mut spawn_spans: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(128);
            let mut cache = ForwardCache::new(model.cfg, 512);

            loop {
                let mut root_moves: [(Board, u32); 4] = [(Board(0), 0); 4];
                let mut n_root = 0usize;
                unique_leaves.clear();
                dedup.clear();
                leaf_refs.clear();
                spawn_spans.clear();

                for dir in Direction::ALL {
                    if let Some((after, reward)) = b.slide(dir) {
                        let r_slot = n_root;
                        root_moves[r_slot] = (after, reward);
                        n_root += 1;

                        let mut mask = after.empty_mask();
                        let empty = mask.count_ones();
                        if empty == 0 {
                            continue;
                        }
                        let inv_e = 1.0 / (empty as f64);
                        while mask != 0 {
                            let pos = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            for (rank, p) in [(1u8, 0.9 * inv_e), (2u8, 0.1 * inv_e)] {
                                let child = after.with_spawn(pos, rank);
                                let ls = leaf_refs.len();
                                for d2 in Direction::ALL {
                                    if let Some((a2, r2)) = child.slide(d2) {
                                        let uid = dedup.intern(a2, &mut unique_leaves);
                                        leaf_refs.push((uid, r2));
                                    }
                                }
                                let le = leaf_refs.len();
                                if le > ls {
                                    spawn_spans.push((r_slot, p, ls, le));
                                }
                            }
                        }
                    }
                }

                if n_root == 0 {
                    break;
                }

                let mut root_future = [0.0f64; 4];
                if !unique_leaves.is_empty() {
                    evals += unique_leaves.len() as u64;
                    model.forward_into_cache_seq(&unique_leaves, &mut cache);
                    for &(r_slot, prob, ls, le) in &spawn_spans {
                        let mut best = f64::NEG_INFINITY;
                        for &(uid, r2) in &leaf_refs[ls..le] {
                            let q = r2 as f64 + cache.values[uid as usize] as f64;
                            if q > best {
                                best = q;
                            }
                        }
                        root_future[r_slot] += prob * best;
                    }
                }

                let mut best_slot = 0usize;
                let mut best_q = f64::NEG_INFINITY;
                for s in 0..n_root {
                    let q = root_moves[s].1 as f64 + root_future[s];
                    if q > best_q {
                        best_q = q;
                        best_slot = s;
                    }
                }

                let (mut after, reward) = root_moves[best_slot];
                score += reward;
                mv += 1;
                after.spawn(&mut rng);
                b = after;
            }
            (b, score, mv, evals)
        })
        .collect();

    let boards: Vec<Board> = per_game.iter().map(|x| x.0).collect();
    let scores: Vec<u32> = per_game.iter().map(|x| x.1).collect();
    let moves: Vec<u32> = per_game.iter().map(|x| x.2).collect();
    let total_evals: u64 = per_game.iter().map(|x| x.3).sum();
    summarize_results(&boards, &scores, &moves, total_evals, t0.elapsed().as_secs_f64())
}

/// Evaluates `num_games` at probability-pruned Batched 3-Ply Expectimax (`min_prob = 0.0` is exact
/// unpruned 3-ply; `min_prob = 0.005` expands all high-probability 3-ply lines and uses `V(after2)`
/// for pruned low-probability tails so there is zero probability-loss bias!).
pub fn eval_relnet_3ply(
    model: &RelNet,
    num_games: usize,
    min_prob: f64,
    base_seed: u64,
) -> EvalSummary {
    struct Move2Node {
        rew2: u32,
        s2_start: u32,
        s2_end: u32,
        pruned_prob: f64,
        fallback_uid: u32, // valid when pruned_prob > 0.0
    }
    struct Spawn2Node {
        p2: f64,
        l3_start: u32,
        l3_end: u32,
    }
    struct Spawn1Node {
        r_slot: u8,
        p1: f64,
        m2_start: u32,
        m2_end: u32,
    }

    let t0 = Instant::now();
    let per_game: Vec<(Board, u32, u32, u64)> = (0..num_games)
        .into_par_iter()
        .map(|g| {
            let mut rng = ChaCha12Rng::seed_from_u64(base_seed + g as u64);
            let mut b = Board::new(&mut rng);
            let mut score = 0u32;
            let mut mv = 0u32;
            let mut evals = 0u64;

            let mut unique_leaves: Vec<Board> = Vec::with_capacity(2048);
            let mut dedup = BoardDedup::new(14); // 16384 slots
            let mut leaf3_refs: Vec<(u32, u32)> = Vec::with_capacity(4096);
            let mut spawn2_nodes: Vec<Spawn2Node> = Vec::with_capacity(2048);
            let mut move2_nodes: Vec<Move2Node> = Vec::with_capacity(512);
            let mut spawn1_nodes: Vec<Spawn1Node> = Vec::with_capacity(128);
            let mut cache = ForwardCache::new(model.cfg, 2048);

            loop {
                let mut root_moves: [(Board, u32); 4] = [(Board(0), 0); 4];
                let mut n_root = 0usize;
                unique_leaves.clear();
                dedup.clear();
                leaf3_refs.clear();
                spawn2_nodes.clear();
                move2_nodes.clear();
                spawn1_nodes.clear();

                for dir in Direction::ALL {
                    if let Some((after1, rew1)) = b.slide(dir) {
                        let r_slot = n_root;
                        root_moves[r_slot] = (after1, rew1);
                        n_root += 1;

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
                                let m2_start = move2_nodes.len() as u32;

                                for d2 in Direction::ALL {
                                    if let Some((after2, rew2)) = child1.slide(d2) {
                                        let s2_start = spawn2_nodes.len() as u32;
                                        let mut pruned_prob = 0.0f64;

                                        let mut mask2 = after2.empty_mask();
                                        let e2 = mask2.count_ones();
                                        if e2 > 0 {
                                            let inv_e2 = 1.0 / (e2 as f64);
                                            let p2_two = 0.9 * inv_e2;
                                            let p2_four = 0.1 * inv_e2;
                                            // Fast-path: if even a 2-spawn at ply 2 is below min_prob,
                                            // stop this branch cleanly at ply 2!
                                            if p1 * p2_two < min_prob {
                                                pruned_prob = 1.0;
                                            } else {
                                                let expand_four = p1 * p2_four >= min_prob;
                                                if !expand_four {
                                                    pruned_prob = 0.1;
                                                }
                                                while mask2 != 0 {
                                                    let pos2 = mask2.trailing_zeros() as usize;
                                                    mask2 &= mask2 - 1;
                                                    // Always expand 2-spawn here since p1 * p2_two >= min_prob
                                                    {
                                                        let child2 = after2.with_spawn(pos2, 1);
                                                        let l3_s = leaf3_refs.len() as u32;
                                                        for d3 in Direction::ALL {
                                                            if let Some((a3, r3)) = child2.slide(d3) {
                                                                let uid = dedup.intern(a3, &mut unique_leaves);
                                                                leaf3_refs.push((uid, r3));
                                                            }
                                                        }
                                                        let l3_e = leaf3_refs.len() as u32;
                                                        if l3_e > l3_s {
                                                            spawn2_nodes.push(Spawn2Node {
                                                                p2: p2_two,
                                                                l3_start: l3_s,
                                                                l3_end: l3_e,
                                                            });
                                                        }
                                                    }
                                                    if expand_four {
                                                        let child2 = after2.with_spawn(pos2, 2);
                                                        let l3_s = leaf3_refs.len() as u32;
                                                        for d3 in Direction::ALL {
                                                            if let Some((a3, r3)) = child2.slide(d3) {
                                                                let uid = dedup.intern(a3, &mut unique_leaves);
                                                                leaf3_refs.push((uid, r3));
                                                            }
                                                        }
                                                        let l3_e = leaf3_refs.len() as u32;
                                                        if l3_e > l3_s {
                                                            spawn2_nodes.push(Spawn2Node {
                                                                p2: p2_four,
                                                                l3_start: l3_s,
                                                                l3_end: l3_e,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let fallback_uid = if pruned_prob > 0.0 {
                                            dedup.intern(after2, &mut unique_leaves)
                                        } else {
                                            0
                                        };
                                        move2_nodes.push(Move2Node {
                                            rew2,
                                            s2_start,
                                            s2_end: spawn2_nodes.len() as u32,
                                            pruned_prob,
                                            fallback_uid,
                                        });
                                    }
                                }

                                let m2_end = move2_nodes.len() as u32;
                                if m2_end > m2_start {
                                    spawn1_nodes.push(Spawn1Node {
                                        r_slot: r_slot as u8,
                                        p1,
                                        m2_start,
                                        m2_end,
                                    });
                                }
                            }
                        }
                    }
                }

                if n_root == 0 {
                    break;
                }

                let mut root_future = [0.0f64; 4];
                if !unique_leaves.is_empty() {
                    evals += unique_leaves.len() as u64;
                    model.forward_into_cache_seq(&unique_leaves, &mut cache);
                    let vals = &cache.values;

                    for s1 in &spawn1_nodes {
                        let mut best_m2 = f64::NEG_INFINITY;
                        for m2 in &move2_nodes[s1.m2_start as usize..s1.m2_end as usize] {
                            let mut v_after2 = if m2.pruned_prob > 0.0 {
                                m2.pruned_prob * (vals[m2.fallback_uid as usize] as f64)
                            } else {
                                0.0
                            };
                            for s2 in &spawn2_nodes[m2.s2_start as usize..m2.s2_end as usize] {
                                let mut best_l3 = f64::NEG_INFINITY;
                                for &(uid, r3) in
                                    &leaf3_refs[s2.l3_start as usize..s2.l3_end as usize]
                                {
                                    let q3 = r3 as f64 + vals[uid as usize] as f64;
                                    if q3 > best_l3 {
                                        best_l3 = q3;
                                    }
                                }
                                v_after2 += s2.p2 * best_l3;
                            }
                            let q2 = m2.rew2 as f64 + v_after2;
                            if q2 > best_m2 {
                                best_m2 = q2;
                            }
                        }
                        root_future[s1.r_slot as usize] += s1.p1 * best_m2;
                    }
                }

                let mut best_slot = 0usize;
                let mut best_q = f64::NEG_INFINITY;
                for s in 0..n_root {
                    let q = root_moves[s].1 as f64 + root_future[s];
                    if q > best_q {
                        best_q = q;
                        best_slot = s;
                    }
                }

                let (mut after, reward) = root_moves[best_slot];
                score += reward;
                mv += 1;
                after.spawn(&mut rng);
                b = after;
            }
            (b, score, mv, evals)
        })
        .collect();

    let boards: Vec<Board> = per_game.iter().map(|x| x.0).collect();
    let scores: Vec<u32> = per_game.iter().map(|x| x.1).collect();
    let moves: Vec<u32> = per_game.iter().map(|x| x.2).collect();
    let total_evals: u64 = per_game.iter().map(|x| x.3).sum();
    summarize_results(&boards, &scores, &moves, total_evals, t0.elapsed().as_secs_f64())
}

/// Evaluates `num_games` at probability-pruned Batched 4-Ply Expectimax with zero probability-loss
/// bias: automatically stays 2–3 ply on wide-open boards and expands full 4-ply on tight crunch
/// boards (`empty = 2..4`, where 16384 is won or lost!), falling back to `V(after)` on pruned tails.
pub fn eval_relnet_4ply(
    model: &RelNet,
    num_games: usize,
    min_prob: f64,
    base_seed: u64,
) -> EvalSummary {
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
        m3_start: u32,
        m3_end: u32,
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
        m2_start: u32,
        m2_end: u32,
    }

    let t0 = Instant::now();
    let per_game: Vec<(Board, u32, u32, u64)> = (0..num_games)
        .into_par_iter()
        .map(|g| {
            let mut rng = ChaCha12Rng::seed_from_u64(base_seed + g as u64);
            let mut b = Board::new(&mut rng);
            let mut score = 0u32;
            let mut mv = 0u32;
            let mut evals = 0u64;

            let mut unique_leaves: Vec<Board> = Vec::with_capacity(4096);
            let mut dedup = BoardDedup::new(15); // 32768 slots
            let mut leaf4_refs: Vec<(u32, u32)> = Vec::with_capacity(8192);
            let mut spawn3_nodes: Vec<Spawn3Node> = Vec::with_capacity(4096);
            let mut move3_nodes: Vec<Move3Node> = Vec::with_capacity(2048);
            let mut spawn2_nodes: Vec<Spawn2Node> = Vec::with_capacity(1024);
            let mut move2_nodes: Vec<Move2Node> = Vec::with_capacity(512);
            let mut spawn1_nodes: Vec<Spawn1Node> = Vec::with_capacity(128);
            let mut cache = ForwardCache::new(model.cfg, 4096);

            loop {
                let mut root_moves: [(Board, u32); 4] = [(Board(0), 0); 4];
                let mut n_root = 0usize;
                unique_leaves.clear();
                dedup.clear();
                leaf4_refs.clear();
                spawn3_nodes.clear();
                move3_nodes.clear();
                spawn2_nodes.clear();
                move2_nodes.clear();
                spawn1_nodes.clear();

                for dir in Direction::ALL {
                    if let Some((after1, rew1)) = b.slide(dir) {
                        let r_slot = n_root;
                        root_moves[r_slot] = (after1, rew1);
                        n_root += 1;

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
                                let m2_start = move2_nodes.len() as u32;

                                for d2 in Direction::ALL {
                                    if let Some((after2, rew2)) = child1.slide(d2) {
                                        let s2_start = spawn2_nodes.len() as u32;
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
                                                        let p12 = p1 * p2;
                                                        let child2 = after2.with_spawn(pos2, rank2);
                                                        let m3_start = move3_nodes.len() as u32;

                                                        for d3 in Direction::ALL {
                                                            if let Some((after3, rew3)) =
                                                                child2.slide(d3)
                                                            {
                                                                let s3_start =
                                                                    spawn3_nodes.len() as u32;
                                                                let mut pruned3 = 0.0f64;

                                                                let mut mask3 =
                                                                    after3.empty_mask();
                                                                let e3 = mask3.count_ones();
                                                                if e3 > 0 {
                                                                    let inv_e3 = 1.0 / (e3 as f64);
                                                                    let p3_two = 0.9 * inv_e3;
                                                                    let p3_four = 0.1 * inv_e3;
                                                                    if p12 * p3_two < min_prob {
                                                                        pruned3 = 1.0;
                                                                    } else {
                                                                        let exp3_four = p12
                                                                            * p3_four
                                                                            >= min_prob;
                                                                        if !exp3_four {
                                                                            pruned3 = 0.1;
                                                                        }
                                                                        while mask3 != 0 {
                                                                            let pos3 = mask3
                                                                                .trailing_zeros()
                                                                                as usize;
                                                                            mask3 &= mask3 - 1;
                                                                            let n_r3 = if exp3_four
                                                                            {
                                                                                2
                                                                            } else {
                                                                                1
                                                                            };
                                                                            for k3 in 0..n_r3 {
                                                                                let (rank3, p3) =
                                                                                    if k3 == 0 {
                                                                                        (1u8, p3_two)
                                                                                    } else {
                                                                                        (
                                                                                            2u8,
                                                                                            p3_four,
                                                                                        )
                                                                                    };
                                                                                let child3 = after3
                                                                                    .with_spawn(
                                                                                        pos3, rank3,
                                                                                    );
                                                                                let l4_s =
                                                                                    leaf4_refs.len()
                                                                                        as u32;
                                                                                for d4 in
                                                                                    Direction::ALL
                                                                                {
                                                                                    if let Some((
                                                                                        a4,
                                                                                        r4,
                                                                                    )) = child3
                                                                                        .slide(d4)
                                                                                    {
                                                                                        let uid = dedup
                                                                                            .intern(
                                                                                                a4,
                                                                                                &mut unique_leaves,
                                                                                            );
                                                                                        leaf4_refs
                                                                                            .push((
                                                                                                uid,
                                                                                                r4,
                                                                                            ));
                                                                                    }
                                                                                }
                                                                                let l4_e =
                                                                                    leaf4_refs.len()
                                                                                        as u32;
                                                                                if l4_e > l4_s {
                                                                                    spawn3_nodes
                                                                                        .push(
                                                                                            Spawn3Node {
                                                                                                p3,
                                                                                                l4_start: l4_s,
                                                                                                l4_end: l4_e,
                                                                                            },
                                                                                        );
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                                let fb3 = if pruned3 > 0.0 {
                                                                    dedup.intern(
                                                                        after3,
                                                                        &mut unique_leaves,
                                                                    )
                                                                } else {
                                                                    0
                                                                };
                                                                move3_nodes.push(Move3Node {
                                                                    rew3,
                                                                    s3_start,
                                                                    s3_end: spawn3_nodes.len()
                                                                        as u32,
                                                                    pruned_prob: pruned3,
                                                                    fallback_uid: fb3,
                                                                });
                                                            }
                                                        }

                                                        let m3_end = move3_nodes.len() as u32;
                                                        if m3_end > m3_start {
                                                            spawn2_nodes.push(Spawn2Node {
                                                                p2,
                                                                m3_start,
                                                                m3_end,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let fb2 = if pruned2 > 0.0 {
                                            dedup.intern(after2, &mut unique_leaves)
                                        } else {
                                            0
                                        };
                                        move2_nodes.push(Move2Node {
                                            rew2,
                                            s2_start,
                                            s2_end: spawn2_nodes.len() as u32,
                                            pruned_prob: pruned2,
                                            fallback_uid: fb2,
                                        });
                                    }
                                }

                                let m2_end = move2_nodes.len() as u32;
                                if m2_end > m2_start {
                                    spawn1_nodes.push(Spawn1Node {
                                        r_slot: r_slot as u8,
                                        p1,
                                        m2_start,
                                        m2_end,
                                    });
                                }
                            }
                        }
                    }
                }

                if n_root == 0 {
                    break;
                }

                let mut root_future = [0.0f64; 4];
                if !unique_leaves.is_empty() {
                    evals += unique_leaves.len() as u64;
                    model.forward_into_cache_seq(&unique_leaves, &mut cache);
                    let vals = &cache.values;

                    for s1 in &spawn1_nodes {
                        let mut best_m2 = f64::NEG_INFINITY;
                        for m2 in &move2_nodes[s1.m2_start as usize..s1.m2_end as usize] {
                            let mut v_after2 = if m2.pruned_prob > 0.0 {
                                m2.pruned_prob * (vals[m2.fallback_uid as usize] as f64)
                            } else {
                                0.0
                            };
                            for s2 in &spawn2_nodes[m2.s2_start as usize..m2.s2_end as usize] {
                                let mut best_m3 = f64::NEG_INFINITY;
                                for m3 in &move3_nodes[s2.m3_start as usize..s2.m3_end as usize] {
                                    let mut v_after3 = if m3.pruned_prob > 0.0 {
                                        m3.pruned_prob * (vals[m3.fallback_uid as usize] as f64)
                                    } else {
                                        0.0
                                    };
                                    for s3 in
                                        &spawn3_nodes[m3.s3_start as usize..m3.s3_end as usize]
                                    {
                                        let mut best_l4 = f64::NEG_INFINITY;
                                        for &(uid, r4) in &leaf4_refs
                                            [s3.l4_start as usize..s3.l4_end as usize]
                                        {
                                            let q4 = r4 as f64 + vals[uid as usize] as f64;
                                            if q4 > best_l4 {
                                                best_l4 = q4;
                                            }
                                        }
                                        v_after3 += s3.p3 * best_l4;
                                    }
                                    let q3 = m3.rew3 as f64 + v_after3;
                                    if q3 > best_m3 {
                                        best_m3 = q3;
                                    }
                                }
                                v_after2 += s2.p2 * best_m3;
                            }
                            let q2 = m2.rew2 as f64 + v_after2;
                            if q2 > best_m2 {
                                best_m2 = q2;
                            }
                        }
                        root_future[s1.r_slot as usize] += s1.p1 * best_m2;
                    }
                }

                let mut best_slot = 0usize;
                let mut best_q = f64::NEG_INFINITY;
                for s in 0..n_root {
                    let q = root_moves[s].1 as f64 + root_future[s];
                    if q > best_q {
                        best_q = q;
                        best_slot = s;
                    }
                }

                let (mut after, reward) = root_moves[best_slot];
                score += reward;
                mv += 1;
                after.spawn(&mut rng);
                b = after;
            }
            (b, score, mv, evals)
        })
        .collect();

    let boards: Vec<Board> = per_game.iter().map(|x| x.0).collect();
    let scores: Vec<u32> = per_game.iter().map(|x| x.1).collect();
    let moves: Vec<u32> = per_game.iter().map(|x| x.2).collect();
    let total_evals: u64 = per_game.iter().map(|x| x.3).sum();
    summarize_results(&boards, &scores, &moves, total_evals, t0.elapsed().as_secs_f64())
}

fn summarize_results(
    boards: &[Board],
    scores: &[u32],
    moves: &[u32],
    total_evals: u64,
    wall_secs: f64,
) -> EvalSummary {
    let n = boards.len() as f64;
    let mut sorted = scores.to_vec();
    sorted.sort_unstable();
    let median_score = if sorted.is_empty() {
        0.0
    } else if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2] as f64
    } else {
        (sorted[sorted.len() / 2 - 1] as f64 + sorted[sorted.len() / 2] as f64) * 0.5
    };
    let max_score = sorted.last().copied().unwrap_or(0);
    let total_score: u64 = scores.iter().map(|&s| s as u64).sum();
    let total_moves: u64 = moves.iter().map(|&m| m as u64).sum();
    let max_tiles: Vec<u32> = boards.iter().map(|b| b.max_tile()).collect();
    let frac = |t: u32| max_tiles.iter().filter(|&&mt| mt >= t).count() as f64 / n;

    EvalSummary {
        games: boards.len(),
        mean_score: total_score as f64 / n,
        median_score,
        max_score,
        mean_moves: total_moves as f64 / n,
        reach_2048: frac(2048),
        reach_4096: frac(4096),
        reach_8192: frac(8192),
        reach_16384: frac(16384),
        reach_32768: frac(32768),
        wall_secs,
        ms_per_move_amortized: if total_moves > 0 {
            (wall_secs * 1000.0) / (total_moves as f64)
        } else {
            0.0
        },
        evals_per_move: if total_moves > 0 {
            (total_evals as f64) / (total_moves as f64)
        } else {
            0.0
        },
    }
}

// ---- Experiment 1: Zero-Shot Scale Generalization Test ----

/// Generates labeled `(afterstate, teacher_value)` samples strictly capped at `max_tile <= max_train_tile`
/// from a frozen N-tuple teacher, then trains both `RelNet-Inv` and `RelNet-Abs` identically and
/// evaluates their zero-shot ability to play beyond `max_train_tile` (e.g., 4096 -> 8192/16384!).
pub fn run_zeroshot_test(
    teacher_path: &Path,
    d_model: usize,
    n_layers: usize,
    max_train_tile: u32,
    samples: usize,
    steps: usize,
    batch_size: usize,
    lr: f32,
    scalar_only: bool,
    inv_only: bool,
    save_path: Option<&Path>,
    seed: u64,
) -> std::io::Result<()> {
    let t0 = Instant::now();
    let teacher = NTupleModel::load_weights(teacher_path, false)?;
    println!(
        "Loaded teacher {:?} in {:.2}s. Collecting {} boards with max_tile <= {}...",
        teacher.layout,
        t0.elapsed().as_secs_f64(),
        samples,
        max_train_tile
    );

    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // Store grouped sibling afterstates per parent board so Dual-Ruler trains within-board ranking!
    let mut parent_groups: Vec<Vec<(Board, f32)>> = Vec::with_capacity(samples / 3);
    let mut total_boards = 0usize;

    let mut g_seed = seed * 10007;
    while total_boards < samples {
        let mut grng = ChaCha12Rng::seed_from_u64(g_seed);
        g_seed += 1;
        let mut b = Board::new(&mut grng);
        loop {
            if b.max_tile() > max_train_tile {
                break;
            }
            let mut best: Option<(Board, f32)> = None;
            let mut legal: Vec<(Board, f32)> = Vec::with_capacity(4);
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    let v = teacher.evaluate(after);
                    let q = reward as f32 + v;
                    if after.max_tile() <= max_train_tile {
                        legal.push((after, v.max(0.0)));
                    }
                    if best.is_none_or(|(_, bq)| q > bq) {
                        best = Some((after, q));
                    }
                }
            }
            let Some((chosen, _)) = best else {
                break;
            };
            if !legal.is_empty() && rng.gen_bool(0.25) {
                total_boards += legal.len();
                parent_groups.push(legal);
            }
            b = chosen;
            b.spawn(&mut grng);
        }
    }

    println!(
        "Collected {} boards in {} parent groups (max_tile <= {}) in {:.2}s.",
        total_boards,
        parent_groups.len(),
        max_train_tile,
        t0.elapsed().as_secs_f64()
    );

    let val_groups = parent_groups.split_off(parent_groups.len().saturating_sub(1000));
    let parents_per_batch = (batch_size / 3).max(16);
    let arms: Vec<(&str, bool)> = if inv_only {
        vec![("RelNet-Inv (Relative)", false)]
    } else {
        vec![
            ("RelNet-Inv (Relative)", false),
            ("RelNet-Abs (Control)", true),
        ]
    };
    for (name, abs_mode) in arms {
        let cfg = RelNetConfig {
            d_model,
            n_heads: 4,
            n_layers,
            abs_mode,
            scalar_only,
        };
        let mut mrng = ChaCha12Rng::seed_from_u64(seed ^ 0x5555_AAAA);
        let mut model = RelNet::new(cfg, &mut mrng);
        let mut opt = AdamW::new(&model, lr, 1e-4, 5.0);
        let mut grads = RelNetGrads::zeros_like(&model);
        let shards = rayon::current_num_threads().min(12).max(1);
        let mut par =
            ParallelBatchTrainer::new(&model, shards, ((parents_per_batch * 4) / shards).max(16));
        let mut b_boards = Vec::with_capacity(parents_per_batch * 4);
        let mut b_targets = Vec::with_capacity(parents_per_batch * 4);
        let mut b_groups = Vec::with_capacity(parents_per_batch);

        println!(
            "\n--- Training {} ({}, {} params, {:.1} KB) for {} steps (cosine LR) ---",
            name,
            if scalar_only { "Scalar+Sib" } else { "DualRuler" },
            model.param_count(),
            (model.param_count() * 4) as f64 / 1024.0,
            steps,
        );
        let train_t0 = Instant::now();
        let mut total_seen = 0usize;
        let eval_stride = (steps / 5).max(1);
        for step in 1..=steps {
            // Cosine LR schedule from lr -> 0.05 * lr
            let prog = (step as f32) / (steps as f32);
            opt.lr = lr * (0.05 + 0.475 * (1.0 + (std::f32::consts::PI * prog).cos()));

            b_boards.clear();
            b_targets.clear();
            b_groups.clear();
            for _ in 0..parents_per_batch {
                let grp = &parent_groups[mrng.gen_range(0..parent_groups.len())];
                let s = b_boards.len();
                for &(bd, tv) in grp {
                    b_boards.push(bd);
                    b_targets.push(tv);
                }
                b_groups.push((s, b_boards.len()));
            }
            total_seen += b_boards.len();
            let (ml, fl, _) =
                par.forward_backward(&model, &b_boards, &b_targets, &b_groups, &mut grads);
            opt.step(&mut model, &grads);

            if step % eval_stride == 0 || step == steps {
                // Held-out Top-1 teacher agreement & MAE diagnostic on val_groups
                let mut vb = Vec::new();
                let mut vt = Vec::new();
                let mut vg = Vec::new();
                for grp in &val_groups {
                    if grp.len() < 2 {
                        continue;
                    }
                    let s = vb.len();
                    for &(bd, tv) in grp {
                        vb.push(bd);
                        vt.push(tv);
                    }
                    vg.push((s, vb.len()));
                }
                let mut vcache = ForwardCache::new(cfg, vb.len());
                model.forward_into_cache(&vb, &mut vcache);
                let mut top1_ok = 0usize;
                let mut mae = 0.0f64;
                for i in 0..vb.len() {
                    mae += (vcache.values[i] as f64 - vt[i] as f64).abs();
                }
                mae /= vb.len().max(1) as f64;
                for &(s, e) in &vg {
                    let t_best = (s..e).max_by(|&a, &b| vt[a].total_cmp(&vt[b])).unwrap();
                    let p_best = (s..e)
                        .max_by(|&a, &b| vcache.values[a].total_cmp(&vcache.values[b]))
                        .unwrap();
                    if t_best == p_best {
                        top1_ok += 1;
                    }
                }
                let acc = 100.0 * (top1_ok as f64) / (vg.len().max(1) as f64);
                let elapsed = train_t0.elapsed().as_secs_f64();
                let bps = total_seen as f64 / elapsed;
                let ev1 = eval_relnet_1ply(&model, 128, 300_000_000);
                ev1.print_line(&format!(
                    "s={step} top1={acc:.1}% mae={:.0}",
                    mae
                ));
                println!(
                    "   loss=({ml:.2},{fl:.2}) lr={:.5} throughput={:.0}k/s",
                    opt.lr,
                    bps / 1e3
                );
            }
        }
        if !abs_mode {
            if let Some(p) = save_path {
                if let Some(parent) = p.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                model.save(p)?;
                println!("Saved RelNet-Inv checkpoint to {}", p.display());
            }
        }
        let ev2 = eval_relnet_2ply(&model, 32, 310_000_000);
        ev2.print_line("  -> 2-ply ZERO-SHOT");
    }

    Ok(())
}

// ---- Experiment 2: Pure From-Scratch Self-Play RL (No Teacher!) ----

// Log-spaced tile-sum frontier thresholds starting at 512 so neural RL activates Frontier within seconds!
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

    fn sample(&self, rng: &mut impl Rng) -> Option<Board> {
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
                let w = b;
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

#[derive(Clone, Copy)]
struct ReplaySample {
    parent: Board,
    chosen_after: Board,
    g_lambda: f32,
}

struct ReplayBuffer {
    items: Vec<ReplaySample>,
    cap: usize,
    cursor: usize,
}

impl ReplayBuffer {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            cap,
            cursor: 0,
        }
    }

    fn push(&mut self, item: ReplaySample) {
        if self.items.len() < self.cap {
            self.items.push(item);
        } else {
            self.items[self.cursor] = item;
            self.cursor = (self.cursor + 1) % self.cap;
        }
    }

    fn len(&self) -> usize {
        self.items.len()
    }
}

#[derive(Clone, Copy)]
struct EnvStep {
    parent: Board,
    chosen_after: Board,
    reward: u32,
    v_pred: f32,
    was_greedy: bool,
}

#[derive(Clone, Debug)]
pub struct RelRlConfig {
    pub out_dir: PathBuf,
    pub net_cfg: RelNetConfig,
    pub lr: f32,
    pub weight_decay: f32,
    pub gamma: f32,
    pub lambda: f32,
    pub anchor_weight: f32,
    pub ema_tau: f32,
    pub epsilon: f64,
    pub frontier_frac: f64,
    pub replay_cap: usize,
    pub num_envs: usize,
    pub parents_per_batch: usize,
    pub target_spawns: usize,
    pub updates_per_step: usize,
    pub max_secs: f64,
    pub eval_every_secs: f64,
    pub eval_games: usize,
    pub eval_2ply_games: usize,
    pub seed: u64,
}

/// Trains `RelNet` purely from scratch with batched self-play, Log-Scale Frontier Restart,
/// Episode TD(lambda) Anchoring, Sibling Multi-Spawn Expectimax Targets, and EMA Target Network.
pub fn run_relnet_rl(cfg: &RelRlConfig) -> std::io::Result<RelNet> {
    fs::create_dir_all(&cfg.out_dir)?;
    let metrics_path = cfg.out_dir.join("metrics.csv");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&metrics_path)?;
        writeln!(
            f,
            "moves,updates,train_secs,abs_loss,sib_loss,mean_v,frontier_top,ply,{}",
            EvalSummary::csv_header()
        )?;
    }

    let mut rng = ChaCha12Rng::seed_from_u64(cfg.seed);
    let mut model = RelNet::new(cfg.net_cfg, &mut rng);
    let mut target_net = model.clone();
    let mut opt = AdamW::new(&model, cfg.lr, cfg.weight_decay, 5.0);
    let mut grads = RelNetGrads::zeros_like(&model);
    let mut frontier = FrontierRing::new();
    let mut replay = ReplayBuffer::new(cfg.replay_cap);

    println!(
        "=== RelNet v2 From-Scratch RL | d={} L={} ({} params, {:.1} KB) | gamma={} lam={} anchor={:.2} | frontier={:.2} | K={} | lr={} ===",
        cfg.net_cfg.d_model,
        cfg.net_cfg.n_layers,
        model.param_count(),
        (model.param_count() * 4) as f64 / 1024.0,
        cfg.gamma,
        cfg.lambda,
        cfg.anchor_weight,
        cfg.frontier_frac,
        cfg.target_spawns,
        cfg.lr
    );

    let mut envs: Vec<Board> = (0..cfg.num_envs).map(|_| Board::new(&mut rng)).collect();
    let mut env_max_bucket: Vec<usize> = envs.iter().map(|&b| FrontierRing::bucket(b)).collect();
    let mut env_trajs: Vec<Vec<EnvStep>> = (0..cfg.num_envs).map(|_| Vec::with_capacity(512)).collect();

    let mut col_cands: Vec<Board> = Vec::with_capacity(cfg.num_envs * 4);
    let mut col_meta: Vec<(usize, u32)> = Vec::with_capacity(cfg.num_envs * 4);
    let mut col_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(cfg.num_envs);
    let mut col_cache = ForwardCache::new(cfg.net_cfg, cfg.num_envs * 4);

    let max_train = cfg.parents_per_batch * 4;
    let mut train_boards: Vec<Board> = Vec::with_capacity(max_train);
    let mut train_targets: Vec<f32> = Vec::with_capacity(max_train);
    let mut train_groups: Vec<(usize, usize)> = Vec::with_capacity(cfg.parents_per_batch);
    // Per parent group: (chosen_idx_in_train_boards, g_lambda)
    let mut group_anchors: Vec<(usize, usize, usize, f32)> = Vec::with_capacity(cfg.parents_per_batch);
    let mut train_cache = ForwardCache::new(cfg.net_cfg, max_train);

    let est_leaves = max_train * cfg.target_spawns.max(1) * 4;
    let mut targ_cands: Vec<Board> = Vec::with_capacity(est_leaves);
    let mut targ_rewards: Vec<u32> = Vec::with_capacity(est_leaves);
    let mut spawn_spans: Vec<(usize, usize, usize)> =
        Vec::with_capacity(max_train * cfg.target_spawns.max(1));
    let mut targ_cache = ForwardCache::new(cfg.net_cfg, est_leaves);

    let mut total_moves = 0u64;
    let mut total_updates = 0u64;
    let mut total_episodes = 0u64;
    let mut train_secs = 0.0f64;
    let mut next_eval_secs = cfg.eval_every_secs;
    let mut best_mean = f64::NEG_INFINITY;
    let mut best_2ply = f64::NEG_INFINITY;
    let mut last_abs_loss = 0.0f32;
    let mut last_sib_loss = 0.0f32;
    let mut last_mean_v = 0.0f32;

    let flush_episode = |traj: &mut Vec<EnvStep>,
                         replay: &mut ReplayBuffer,
                         gamma: f32,
                         lambda: f32| {
        let n = traj.len();
        if n == 0 {
            return;
        }
        // Backward discounted TD(lambda) return anchored to true terminal 0.0!
        let mut g_lam = 0.0f32;
        replay.push(ReplaySample {
            parent: traj[n - 1].parent,
            chosen_after: traj[n - 1].chosen_after,
            g_lambda: 0.0,
        });
        for t in (0..n - 1).rev() {
            let next = &traj[t + 1];
            let v_next = next.v_pred.max(0.0);
            g_lam = if next.was_greedy {
                next.reward as f32 + gamma * ((1.0 - lambda) * v_next + lambda * g_lam)
            } else {
                // Cut eligibility trace on exploratory random move.
                next.reward as f32 + gamma * v_next
            };
            replay.push(ReplaySample {
                parent: traj[t].parent,
                chosen_after: traj[t].chosen_after,
                g_lambda: g_lam,
            });
        }
        traj.clear();
    };

    loop {
        let step_t0 = Instant::now();

        // 1. Collect 1 batched step across all `num_envs` parallel boards.
        col_cands.clear();
        col_meta.clear();
        col_ranges.clear();

        for e in 0..cfg.num_envs {
            let b = envs[e];
            let start = col_cands.len();
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    col_cands.push(after);
                    col_meta.push((e, reward));
                }
            }
            let end = col_cands.len();
            if end == start {
                flush_episode(&mut env_trajs[e], &mut replay, cfg.gamma, cfg.lambda);
                total_episodes += 1;
                let nb = if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                    frontier.sample(&mut rng).unwrap_or_else(|| Board::new(&mut rng))
                } else {
                    Board::new(&mut rng)
                };
                envs[e] = nb;
                env_max_bucket[e] = FrontierRing::bucket(nb);
            } else {
                col_ranges.push((e, start, end));
            }
        }

        if !col_cands.is_empty() {
            model.forward_into_cache(&col_cands, &mut col_cache);
            for &(e, start, end) in &col_ranges {
                let mut best_i = start;
                let mut best_q = f32::NEG_INFINITY;
                for i in start..end {
                    let q = col_meta[i].1 as f32 + cfg.gamma * col_cache.values[i];
                    if q > best_q {
                        best_q = q;
                        best_i = i;
                    }
                }
                let (chosen, was_greedy) = if cfg.epsilon > 0.0 && rng.gen_bool(cfg.epsilon) {
                    let r = rng.gen_range(start..end);
                    (r, r == best_i)
                } else {
                    (best_i, true)
                };

                let after = col_cands[chosen];
                let reward = col_meta[chosen].1;
                let v_pred = col_cache.values[chosen];
                env_trajs[e].push(EnvStep {
                    parent: envs[e],
                    chosen_after: after,
                    reward,
                    v_pred,
                    was_greedy,
                });

                let mut next = after;
                next.spawn(&mut rng);
                total_moves += 1;

                if next.is_terminal() {
                    flush_episode(&mut env_trajs[e], &mut replay, cfg.gamma, cfg.lambda);
                    total_episodes += 1;
                    let nb = if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                        frontier.sample(&mut rng).unwrap_or_else(|| Board::new(&mut rng))
                    } else {
                        Board::new(&mut rng)
                    };
                    envs[e] = nb;
                    env_max_bucket[e] = FrontierRing::bucket(nb);
                } else {
                    if cfg.frontier_frac > 0.0 {
                        let bk = FrontierRing::bucket(next);
                        if bk > env_max_bucket[e] {
                            frontier.push(bk, next);
                            env_max_bucket[e] = bk;
                        }
                    }
                    envs[e] = next;
                }
            }
        }

        // 2. Gradient updates: TD(lambda)-Anchored Sibling Multi-Spawn Expectimax Targets.
        if replay.len() >= cfg.parents_per_batch * 16 {
            let k_spawns = cfg.target_spawns.max(1);
            let inv_k = 1.0f32 / (k_spawns as f32);

            for _ in 0..cfg.updates_per_step {
                train_boards.clear();
                train_targets.clear();
                train_groups.clear();
                group_anchors.clear();
                targ_cands.clear();
                targ_rewards.clear();
                spawn_spans.clear();

                for _ in 0..cfg.parents_per_batch {
                    let sample = replay.items[rng.gen_range(0..replay.len())];
                    let g_start = train_boards.len();
                    let mut chosen_slot = g_start;

                    for dir in Direction::ALL {
                        if let Some((after, _rew)) = sample.parent.slide(dir) {
                            let a_idx = train_boards.len();
                            if after == sample.chosen_after {
                                chosen_slot = a_idx;
                            }
                            train_boards.push(after);
                            train_targets.push(0.0);

                            for _ in 0..k_spawns {
                                let mut spawned = after;
                                if spawned.spawn(&mut rng) {
                                    let ls = targ_cands.len();
                                    for d2 in Direction::ALL {
                                        if let Some((a2, r2)) = spawned.slide(d2) {
                                            targ_cands.push(a2);
                                            targ_rewards.push(r2);
                                        }
                                    }
                                    let le = targ_cands.len();
                                    if le > ls {
                                        spawn_spans.push((a_idx, ls, le));
                                    }
                                }
                            }
                        }
                    }
                    let g_end = train_boards.len();
                    if g_end > g_start {
                        train_groups.push((g_start, g_end));
                        group_anchors.push((g_start, g_end, chosen_slot, sample.g_lambda));
                    }
                }

                if !targ_cands.is_empty() {
                    target_net.forward_into_cache(&targ_cands, &mut targ_cache);
                    for &(a_idx, ls, le) in &spawn_spans {
                        let mut best = f32::NEG_INFINITY;
                        for j in ls..le {
                            let q = targ_rewards[j] as f32 + cfg.gamma * targ_cache.values[j];
                            if q > best {
                                best = q;
                            }
                        }
                        train_targets[a_idx] += best.max(0.0) * inv_k;
                    }
                }

                // Anchor every sibling group's level to the executed move's true multi-step TD(lambda) return
                // while preserving exact 1-step Expectimax differences among siblings!
                if cfg.anchor_weight > 0.0 {
                    for &(g_start, g_end, chosen_slot, g_lam) in &group_anchors {
                        let shift = cfg.anchor_weight * (g_lam - train_targets[chosen_slot]);
                        for idx in g_start..g_end {
                            train_targets[idx] = (train_targets[idx] + shift).max(0.0);
                        }
                    }
                }

                model.forward_into_cache(&train_boards, &mut train_cache);
                let (al, sl) = model.backward_dual_ruler(
                    &train_cache,
                    &train_targets,
                    Some(&train_groups),
                    &mut grads,
                );
                last_abs_loss = al;
                last_sib_loss = sl;
                last_mean_v = train_cache.values.iter().sum::<f32>()
                    / (train_cache.values.len().max(1) as f32);

                opt.step(&mut model, &grads);
                target_net.ema_update_from(&model, cfg.ema_tau);
                total_updates += 1;
            }
        }

        train_secs += step_t0.elapsed().as_secs_f64();

        let done = train_secs >= cfg.max_secs;
        if train_secs >= next_eval_secs || done {
            let ev = eval_relnet_1ply(&model, cfg.eval_games, 400_000_000);
            let top_thr = frontier.top_threshold();
            let label = format!(
                "t={:3.0}s u={} V={:.0}",
                train_secs, total_updates, last_mean_v
            );
            ev.print_line(&label);
            println!(
                "   ep={} moves={}k loss=({:.3},{:.3}) frontier_top={}",
                total_episodes,
                total_moves / 1000,
                last_abs_loss,
                last_sib_loss,
                top_thr
            );
            let mut f = OpenOptions::new().append(true).open(&metrics_path)?;
            writeln!(
                f,
                "{},{},{:.3},{:.5},{:.5},{:.1},{},1,{}",
                total_moves,
                total_updates,
                train_secs,
                last_abs_loss,
                last_sib_loss,
                last_mean_v,
                top_thr,
                ev.to_csv_row(&label)
            )?;
            if cfg.eval_2ply_games > 0 {
                let ev2 = eval_relnet_2ply(&model, cfg.eval_2ply_games, 410_000_000);
                let l2 = format!("  -> 2-ply ({:3.0}s)", train_secs);
                ev2.print_line(&l2);
                writeln!(
                    f,
                    "{},{},{:.3},{:.5},{:.5},{:.1},{},2,{}",
                    total_moves,
                    total_updates,
                    train_secs,
                    last_abs_loss,
                    last_sib_loss,
                    last_mean_v,
                    top_thr,
                    ev2.to_csv_row(&l2)
                )?;
                if ev2.mean_score > best_2ply {
                    best_2ply = ev2.mean_score;
                    model.save(&cfg.out_dir.join("best_2ply.bin"))?;
                }
            }
            if ev.mean_score > best_mean {
                best_mean = ev.mean_score;
                model.save(&cfg.out_dir.join("best.bin"))?;
            }
            while next_eval_secs <= train_secs {
                next_eval_secs += cfg.eval_every_secs;
            }
        }

        if done {
            break;
        }
    }

    model.save(&cfg.out_dir.join("latest.bin"))?;
    println!(
        "Finished RelNet v2 RL: {} ep, {} moves, {} updates in {:.2}s ({:.1}k moves/min)",
        total_episodes,
        total_moves,
        total_updates,
        train_secs,
        (total_moves as f64 / train_secs) * 60.0 / 1e3
    );
    Ok(model)
}

// ---- Experiment 3: Pure-DL Exact 2-Ply Expectimax Expert Iteration (Zero Teacher!) ----

#[derive(Clone, Copy)]
struct ExitSample {
    n_sibs: u8,
    boards: [Board; 4],
    targets: [f32; 4],
}

struct ExitReplay {
    items: Vec<ExitSample>,
    cap: usize,
    cursor: usize,
}

impl ExitReplay {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            cap,
            cursor: 0,
        }
    }

    fn push(&mut self, item: ExitSample) {
        if self.items.len() < self.cap {
            self.items.push(item);
        } else {
            self.items[self.cursor] = item;
            self.cursor = (self.cursor + 1) % self.cap;
        }
    }

    fn len(&self) -> usize {
        self.items.len()
    }
}

#[derive(Clone, Debug)]
pub struct RelExitConfig {
    pub out_dir: PathBuf,
    pub resume: Option<PathBuf>,
    pub net_cfg: RelNetConfig,
    pub lr: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub gamma: f32,
    pub lambda: f32,
    pub anchor_weight: f32,
    pub ema_tau: f32,
    pub double_q: bool,
    pub epsilon: f64,
    pub frontier_frac: f64,
    pub games_per_iter: usize,
    pub replay_cap: usize,
    pub parents_per_batch: usize,
    pub replay_ratio: f64,
    pub max_secs: f64,
    pub eval_every_secs: f64,
    pub eval_games: usize,
    pub eval_2ply_games: usize,
    pub seed: u64,
}

#[derive(Clone, Copy)]
struct ExitStep {
    n_sibs: usize,
    sibs: [Board; 4],
    v_ex: [f32; 4],
    p_live: [f32; 4],
    chosen_slot: usize,
    reward: u32,
    was_greedy: bool,
}

struct EpisodeOutput {
    samples: Vec<ExitSample>,
    frontier_adds: Vec<(usize, Board)>,
    moves: u64,
    score: u32,
    from_frontier: bool,
}

#[allow(clippy::too_many_arguments)]
fn play_exit_episode(
    model: &RelNet,
    target_net: Option<&RelNet>,
    start_board: Board,
    from_frontier: bool,
    gamma: f32,
    lambda: f32,
    anchor_weight: f32,
    epsilon: f64,
    seed: u64,
) -> EpisodeOutput {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut b = start_board;
    let mut max_bk = FrontierRing::bucket(b);
    let mut score = 0u32;
    let mut moves = 0u64;

    let mut unique_leaves: Vec<Board> = Vec::with_capacity(512);
    let mut dedup = BoardDedup::new(11);
    let mut leaf_refs: Vec<(u32, u32)> = Vec::with_capacity(512);
    let mut spawn_spans: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(128);
    let mut cache = ForwardCache::new(model.cfg, 512);
    // For Clipped Double-Q: evaluate only winning leaves with `target_net` (~20% overhead, kills max-hallucination!)
    let mut win_leaves: Vec<Board> = Vec::with_capacity(128);
    let mut win_dedup = BoardDedup::new(9);
    let mut win_meta: Vec<(usize, f64, u32, f64, u32)> = Vec::with_capacity(128); // (r_slot, prob, r2, v_actor, win_uid)
    let mut targ_cache = ForwardCache::new(model.cfg, 128);
    let mut traj: Vec<ExitStep> = Vec::with_capacity(512);
    let mut frontier_adds: Vec<(usize, Board)> = Vec::new();

    loop {
        let mut root_boards = [Board(0); 4];
        let mut root_rewards = [0u32; 4];
        let mut n_root = 0usize;
        let mut p_live = [0.0f64; 4];

        unique_leaves.clear();
        dedup.clear();
        leaf_refs.clear();
        spawn_spans.clear();

        for dir in Direction::ALL {
            if let Some((after, reward)) = b.slide(dir) {
                let r_slot = n_root;
                root_boards[r_slot] = after;
                root_rewards[r_slot] = reward;
                n_root += 1;

                let mut mask = after.empty_mask();
                let empty = mask.count_ones();
                if empty == 0 {
                    continue;
                }
                let inv_e = 1.0 / (empty as f64);
                while mask != 0 {
                    let pos = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    for (rank, p) in [(1u8, 0.9 * inv_e), (2u8, 0.1 * inv_e)] {
                        let child = after.with_spawn(pos, rank);
                        let ls = leaf_refs.len();
                        for d2 in Direction::ALL {
                            if let Some((a2, r2)) = child.slide(d2) {
                                let uid = dedup.intern(a2, &mut unique_leaves);
                                leaf_refs.push((uid, r2));
                            }
                        }
                        let le = leaf_refs.len();
                        if le > ls {
                            p_live[r_slot] += p;
                            spawn_spans.push((r_slot, p, ls, le));
                        }
                    }
                }
            }
        }

        if n_root == 0 {
            break;
        }

        let mut v_ex_f64 = [0.0f64; 4];
        if !unique_leaves.is_empty() {
            model.forward_into_cache_seq(&unique_leaves, &mut cache);
            if let Some(tnet) = target_net {
                win_leaves.clear();
                win_dedup.clear();
                win_meta.clear();
                for &(r_slot, prob, ls, le) in &spawn_spans {
                    let mut best_q = f64::NEG_INFINITY;
                    let mut best_uid = 0u32;
                    let mut best_r2 = 0u32;
                    let mut best_va = 0.0f64;
                    for &(uid, r2) in &leaf_refs[ls..le] {
                        let va = cache.values[uid as usize] as f64;
                        let q = r2 as f64 + (gamma as f64) * va;
                        if q > best_q {
                            best_q = q;
                            best_uid = uid;
                            best_r2 = r2;
                            best_va = va;
                        }
                    }
                    let w_id = win_dedup.intern(unique_leaves[best_uid as usize], &mut win_leaves);
                    win_meta.push((r_slot, prob, best_r2, best_va, w_id));
                }
                tnet.forward_into_cache_seq(&win_leaves, &mut targ_cache);
                for &(r_slot, prob, r2, va, w_id) in &win_meta {
                    let vt = targ_cache.values[w_id as usize] as f64;
                    let v_clip = va.min(vt);
                    let q = (r2 as f64 + (gamma as f64) * v_clip).max(0.0);
                    v_ex_f64[r_slot] += prob * q;
                }
            } else {
                for &(r_slot, prob, ls, le) in &spawn_spans {
                    let mut best = f64::NEG_INFINITY;
                    for &(uid, r2) in &leaf_refs[ls..le] {
                        let q = r2 as f64 + (gamma as f64) * (cache.values[uid as usize] as f64);
                        if q > best {
                            best = q;
                        }
                    }
                    v_ex_f64[r_slot] += prob * best.max(0.0);
                }
            }
        }

        let mut best_slot = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        for s in 0..n_root {
            let q = root_rewards[s] as f64 + (gamma as f64) * v_ex_f64[s];
            if q > best_q {
                best_q = q;
                best_slot = s;
            }
        }

        let (chosen_slot, was_greedy) = if epsilon > 0.0 && rng.gen_bool(epsilon) {
            let r = rng.gen_range(0..n_root);
            (r, r == best_slot)
        } else {
            (best_slot, true)
        };

        let mut v_ex = [0.0f32; 4];
        let mut p_live_f32 = [0.0f32; 4];
        for s in 0..n_root {
            v_ex[s] = v_ex_f64[s] as f32;
            p_live_f32[s] = p_live[s] as f32;
        }

        traj.push(ExitStep {
            n_sibs: n_root,
            sibs: root_boards,
            v_ex,
            p_live: p_live_f32,
            chosen_slot,
            reward: root_rewards[chosen_slot],
            was_greedy,
        });

        let mut after = root_boards[chosen_slot];
        score += root_rewards[chosen_slot];
        moves += 1;
        after.spawn(&mut rng);
        if after.is_terminal() {
            break;
        }
        let bk = FrontierRing::bucket(after);
        if bk > max_bk {
            frontier_adds.push((bk, after));
            max_bk = bk;
        }
        b = after;
    }

    // Backward TD(lambda) anchored to true terminal 0.0, combined with exact zero-variance
    // 2-ply sibling Expectimax values!
    let n = traj.len();
    let mut samples = Vec::with_capacity(n);
    if n > 0 {
        let mut g_lam = 0.0f32;
        for t in (0..n).rev() {
            if t + 1 < n {
                let next = &traj[t + 1];
                let v_next = next.v_ex[next.chosen_slot].max(0.0);
                g_lam = if next.was_greedy {
                    next.reward as f32 + gamma * ((1.0 - lambda) * v_next + lambda * g_lam)
                } else {
                    next.reward as f32 + gamma * v_next
                };
            } else {
                g_lam = 0.0;
            }
            let st = &traj[t];
            let v_chosen = st.v_ex[st.chosen_slot];
            let shift = anchor_weight * (g_lam - v_chosen);
            let mut targets = [0.0f32; 4];
            for s in 0..st.n_sibs {
                // Survival-weighted shift preserves exact 2-ply sibling gaps for live moves
                // while keeping guaranteed-terminal moves strictly at 0.0.
                let s_shift = if shift > 0.0 {
                    st.p_live[s] * shift
                } else {
                    shift
                };
                targets[s] = (st.v_ex[s] + s_shift).max(0.0);
            }
            samples.push(ExitSample {
                n_sibs: st.n_sibs as u8,
                boards: st.sibs,
                targets,
            });
        }
    }

    EpisodeOutput {
        samples,
        frontier_adds,
        moves,
        score,
        from_frontier,
    }
}

/// Pure-DL Exact 2-Ply Expectimax Expert Iteration (AlphaZero-style iterative self-play + stationary SGD).
pub fn run_relnet_exit(cfg: &RelExitConfig) -> std::io::Result<RelNet> {
    fs::create_dir_all(&cfg.out_dir)?;
    let metrics_path = cfg.out_dir.join("metrics.csv");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&metrics_path)?;
        writeln!(
            f,
            "iter,moves,updates,train_secs,abs_loss,sib_loss,mean_v,sp_mean,frontier_top,ply,{}",
            EvalSummary::csv_header()
        )?;
    }

    let mut rng = ChaCha12Rng::seed_from_u64(cfg.seed);
    let mut model = if let Some(ref p) = cfg.resume {
        let m = RelNet::load(p)?;
        println!("Resumed RelNet v2 weights from {}", p.display());
        m
    } else {
        RelNet::new(cfg.net_cfg, &mut rng)
    };
    let mut ema_net = model.clone();
    let mut opt = AdamW::new(&model, cfg.lr, cfg.weight_decay, 5.0);
    let mut grads = RelNetGrads::zeros_like(&model);
    let mut frontier = FrontierRing::new();
    let mut replay = ExitReplay::new(cfg.replay_cap);

    println!(
        "=== RelNet v2 Exact 2-Ply Expert Iteration | d={} L={} ({} params, {:.1} KB) | gamma={} lam={} anchor={:.2} cdq={} tau={:.2} | frontier={:.2} | games/iter={} ratio={:.1} lr={}..{} ===",
        model.cfg.d_model,
        model.cfg.n_layers,
        model.param_count(),
        (model.param_count() * 4) as f64 / 1024.0,
        cfg.gamma,
        cfg.lambda,
        cfg.anchor_weight,
        cfg.double_q,
        cfg.ema_tau,
        cfg.frontier_frac,
        cfg.games_per_iter,
        cfg.replay_ratio,
        cfg.lr,
        cfg.lr_min
    );

    let max_train = cfg.parents_per_batch * 4;
    let mut train_boards: Vec<Board> = Vec::with_capacity(max_train);
    let mut train_targets: Vec<f32> = Vec::with_capacity(max_train);
    let mut train_groups: Vec<(usize, usize)> = Vec::with_capacity(cfg.parents_per_batch);
    let num_shards = rayon::current_num_threads().min(12).max(1);
    let mut par_trainer =
        ParallelBatchTrainer::new(&model, num_shards, (max_train / num_shards).max(16));

    let mut iter_num = 0u64;
    let mut total_moves = 0u64;
    let mut total_updates = 0u64;
    let mut total_episodes = 0u64;
    let mut train_secs = 0.0f64;
    let mut next_eval_secs = cfg.eval_every_secs;
    let mut best_mean = f64::NEG_INFINITY;
    let mut best_2ply = f64::NEG_INFINITY;
    let mut last_abs_loss = 0.0f32;
    let mut last_sib_loss = 0.0f32;
    let mut last_mean_v = 0.0f32;
    let mut last_sp_mean = 0.0f64;

    loop {
        let iter_t0 = Instant::now();
        iter_num += 1;

        // Phase 1: Stationary Rayon-parallel Exact 2-ply Expectimax self-play.
        let starts: Vec<(Board, bool, u64)> = (0..cfg.games_per_iter)
            .map(|_| {
                let s = rng.gen_range(0..=u64::MAX);
                if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                    if let Some(fb) = frontier.sample_linear(&mut rng) {
                        return (fb, true, s);
                    }
                }
                (Board::new(&mut rng), false, s)
            })
            .collect();

        let tnet_ref = if cfg.double_q { Some(&ema_net) } else { None };
        let outputs: Vec<EpisodeOutput> = starts
            .into_par_iter()
            .map(|(sb, is_fr, s)| {
                play_exit_episode(
                    &model,
                    tnet_ref,
                    sb,
                    is_fr,
                    cfg.gamma,
                    cfg.lambda,
                    cfg.anchor_weight,
                    cfg.epsilon,
                    s,
                )
            })
            .collect();

        let mut new_parents = 0usize;
        let mut fresh_score_sum = 0u64;
        let mut fresh_games = 0u64;
        for out in outputs {
            total_episodes += 1;
            total_moves += out.moves;
            new_parents += out.samples.len();
            if !out.from_frontier {
                fresh_score_sum += out.score as u64;
                fresh_games += 1;
            }
            for (bk, bd) in out.frontier_adds {
                frontier.push(bk, bd);
            }
            for smp in out.samples {
                replay.push(smp);
            }
        }
        if fresh_games > 0 {
            last_sp_mean = fresh_score_sum as f64 / fresh_games as f64;
        }

        // Phase 2: Stationary supervised SGD on fresh replay window with cosine LR decay.
        let prog = (train_secs / cfg.max_secs).clamp(0.0, 1.0) as f32;
        opt.lr = cfg.lr_min
            + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + (std::f32::consts::PI * prog).cos());
        let n_updates = (((new_parents as f64) / (cfg.parents_per_batch as f64)) * cfg.replay_ratio)
            .round()
            .clamp(32.0, 512.0) as usize;

        if replay.len() >= cfg.parents_per_batch {
            let mut sum_al = 0.0f32;
            let mut sum_sl = 0.0f32;
            let mut sum_v = 0.0f32;
            for _ in 0..n_updates {
                train_boards.clear();
                train_targets.clear();
                train_groups.clear();

                for _ in 0..cfg.parents_per_batch {
                    let smp = replay.items[rng.gen_range(0..replay.len())];
                    let s_start = train_boards.len();
                    let m = smp.n_sibs as usize;
                    for i in 0..m {
                        train_boards.push(smp.boards[i]);
                        train_targets.push(smp.targets[i]);
                    }
                    train_groups.push((s_start, train_boards.len()));
                }

                let (al, sl, mv) = par_trainer.forward_backward(
                    &model,
                    &train_boards,
                    &train_targets,
                    &train_groups,
                    &mut grads,
                );
                sum_al += al;
                sum_sl += sl;
                sum_v += mv;

                opt.step(&mut model, &grads);
                total_updates += 1;
            }
            let inv_u = 1.0 / (n_updates as f32);
            last_abs_loss = sum_al * inv_u;
            last_sib_loss = sum_sl * inv_u;
            last_mean_v = sum_v * inv_u;
            ema_net.ema_update_from(&model, cfg.ema_tau);
        }

        train_secs += iter_t0.elapsed().as_secs_f64();

        let done = train_secs >= cfg.max_secs;
        if train_secs >= next_eval_secs || done {
            let ev = eval_relnet_1ply(&model, cfg.eval_games, 400_000_000);
            let top_thr = frontier.top_threshold();
            let label = format!(
                "g={iter_num} t={:3.0}s V={:.0}",
                train_secs, last_mean_v
            );
            ev.print_line(&label);
            println!(
                "   ep={} moves={}k upd={} loss=({:.3},{:.3}) sp2ply={:.0} frontier_top={}",
                total_episodes,
                total_moves / 1000,
                total_updates,
                last_abs_loss,
                last_sib_loss,
                last_sp_mean,
                top_thr
            );
            let mut f = OpenOptions::new().append(true).open(&metrics_path)?;
            writeln!(
                f,
                "{},{},{},{:.3},{:.5},{:.5},{:.1},{:.1},{},1,{}",
                iter_num,
                total_moves,
                total_updates,
                train_secs,
                last_abs_loss,
                last_sib_loss,
                last_mean_v,
                last_sp_mean,
                top_thr,
                ev.to_csv_row(&label)
            )?;
            if cfg.eval_2ply_games > 0 {
                let ev2 = eval_relnet_2ply(&model, cfg.eval_2ply_games, 410_000_000);
                let l2 = format!("  -> 2-ply (g={iter_num}, {:3.0}s)", train_secs);
                ev2.print_line(&l2);
                writeln!(
                    f,
                    "{},{},{},{:.3},{:.5},{:.5},{:.1},{:.1},{},2,{}",
                    iter_num,
                    total_moves,
                    total_updates,
                    train_secs,
                    last_abs_loss,
                    last_sib_loss,
                    last_mean_v,
                    last_sp_mean,
                    top_thr,
                    ev2.to_csv_row(&l2)
                )?;
                if ev2.mean_score > best_2ply {
                    best_2ply = ev2.mean_score;
                    model.save(&cfg.out_dir.join("best_2ply.bin"))?;
                }
            }
            if ev.mean_score > best_mean {
                best_mean = ev.mean_score;
                model.save(&cfg.out_dir.join("best.bin"))?;
            }
            while next_eval_secs <= train_secs {
                next_eval_secs += cfg.eval_every_secs;
            }
        }

        if done {
            break;
        }
    }

    model.save(&cfg.out_dir.join("latest.bin"))?;
    ema_net.save(&cfg.out_dir.join("ema_latest.bin"))?;
    println!(
        "Finished RelNet v2 ExIt: {} iters, {} ep, {} moves, {} updates in {:.2}s ({:.1}k moves/min)",
        iter_num,
        total_episodes,
        total_moves,
        total_updates,
        train_secs,
        (total_moves as f64 / train_secs) * 60.0 / 1e3
    );
    Ok(model)
}

// ---- Experiment 4: High-Throughput 12-Core Fresh Double-Q n-Step Afterstate TD + Frontier ----

#[derive(Clone, Copy)]
struct TdSample {
    after: Board,
    sum_r: f32,
    gamma_pow: f32,
    bootstrap_board: Board,
    is_terminal: bool,
}

struct TdReplay {
    items: Vec<TdSample>,
    cap: usize,
    cursor: usize,
}

impl TdReplay {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            cap,
            cursor: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: TdSample) {
        if self.items.len() < self.cap {
            self.items.push(item);
        } else {
            self.items[self.cursor] = item;
            self.cursor = (self.cursor + 1) % self.cap;
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }
}

#[derive(Clone, Debug)]
pub struct RelTdConfig {
    pub out_dir: PathBuf,
    pub resume: Option<PathBuf>,
    pub net_cfg: RelNetConfig,
    pub lr: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub gamma: f32,
    pub n_step: usize,
    pub ema_tau: f32,
    pub clip_double_q: bool,
    pub exact_target: bool,
    pub epsilon: f64,
    pub frontier_frac: f64,
    pub scout_games: usize,
    pub scout_every_secs: f64,
    pub sib_distill: bool,
    pub num_envs: usize,
    pub replay_cap: usize,
    pub batch_size: usize,
    pub updates_per_step: usize,
    pub max_secs: f64,
    pub eval_every_secs: f64,
    pub eval_games: usize,
    pub eval_2ply_games: usize,
    pub seed: u64,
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

struct ScoutOutput {
    samples: Vec<TdSample>,
    sib_samples: Vec<ExitSample>,
    term_afters: Vec<Board>,
    frontier_adds: Vec<(usize, Board)>,
    moves: u64,
    score: u32,
    from_frontier: bool,
}

/// Runs one Rayon-worker exact 2-ply Expectimax scout episode to push the Frontier Bank into
/// higher tile buckets (8k -> 16k -> 24k -> 32k) and inject high-quality n-step transitions.
fn run_scout_2ply_episode(
    model: &RelNet,
    start_board: Board,
    from_frontier: bool,
    gamma: f32,
    n_step: usize,
    seed: u64,
) -> ScoutOutput {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut b = start_board;
    let mut max_bk = FrontierRing::bucket(b);
    let mut score = 0u32;
    let mut moves = 0u64;

    let mut unique_leaves: Vec<Board> = Vec::with_capacity(512);
    let mut dedup = BoardDedup::new(11);
    let mut leaf_refs: Vec<(u32, u32)> = Vec::with_capacity(512);
    let mut spawn_spans: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(128);
    let mut cache = ForwardCache::new(model.cfg, 512);
    let mut hist: std::collections::VecDeque<(Board, u32)> =
        std::collections::VecDeque::with_capacity(n_step + 2);
    let mut tail: std::collections::VecDeque<Board> = std::collections::VecDeque::with_capacity(14);
    let mut samples: Vec<TdSample> = Vec::with_capacity(2048);
    let mut sib_samples: Vec<ExitSample> = Vec::with_capacity(2048);
    let mut frontier_adds: Vec<(usize, Board)> = Vec::new();

    loop {
        let mut root_moves: [(Board, u32); 4] = [(Board(0), 0); 4];
        let mut n_root = 0usize;
        unique_leaves.clear();
        dedup.clear();
        leaf_refs.clear();
        spawn_spans.clear();

        for dir in Direction::ALL {
            if let Some((after, reward)) = b.slide(dir) {
                let r_slot = n_root;
                root_moves[r_slot] = (after, reward);
                n_root += 1;

                let mut mask = after.empty_mask();
                let empty = mask.count_ones();
                if empty == 0 {
                    continue;
                }
                let inv_e = 1.0 / (empty as f64);
                while mask != 0 {
                    let pos = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    for (rank, p) in [(1u8, 0.9 * inv_e), (2u8, 0.1 * inv_e)] {
                        let child = after.with_spawn(pos, rank);
                        let ls = leaf_refs.len();
                        for d2 in Direction::ALL {
                            if let Some((a2, r2)) = child.slide(d2) {
                                let uid = dedup.intern(a2, &mut unique_leaves);
                                leaf_refs.push((uid, r2));
                            }
                        }
                        let le = leaf_refs.len();
                        if le > ls {
                            spawn_spans.push((r_slot, p, ls, le));
                        }
                    }
                }
            }
        }

        if n_root == 0 {
            break;
        }

        let mut root_future = [0.0f64; 4];
        if !unique_leaves.is_empty() {
            model.forward_into_cache_seq(&unique_leaves, &mut cache);
            for &(r_slot, prob, ls, le) in &spawn_spans {
                let mut best = f64::NEG_INFINITY;
                for &(uid, r2) in &leaf_refs[ls..le] {
                    let q = r2 as f64 + (gamma as f64) * (cache.values[uid as usize] as f64);
                    if q > best {
                        best = q;
                    }
                }
                root_future[r_slot] += prob * best.max(0.0);
            }
        }

        let mut best_slot = 0usize;
        let mut best_q = f64::NEG_INFINITY;
        for s in 0..n_root {
            let q = root_moves[s].1 as f64 + (gamma as f64) * root_future[s];
            if q > best_q {
                best_q = q;
                best_slot = s;
            }
        }

        if n_root >= 2 {
            let mut sb = [Board(0); 4];
            let mut st = [0.0f32; 4];
            for s in 0..n_root {
                sb[s] = root_moves[s].0;
                st[s] = root_future[s] as f32;
            }
            sib_samples.push(ExitSample {
                n_sibs: n_root as u8,
                boards: sb,
                targets: st,
            });
        }

        let (after, reward) = root_moves[best_slot];
        hist.push_back((after, reward));
        if tail.len() >= 12 {
            tail.pop_front();
        }
        tail.push_back(after);
        score += reward;
        moves += 1;

        let mut next = after;
        next.spawn(&mut rng);
        if next.is_terminal() {
            while let Some((after_i, _)) = hist.pop_front() {
                let mut sum_r = 0.0f32;
                let mut gp = 1.0f32;
                for &(_, r) in hist.iter() {
                    sum_r += gp * (r as f32);
                    gp *= gamma;
                }
                samples.push(TdSample {
                    after: after_i,
                    sum_r,
                    gamma_pow: 0.0,
                    bootstrap_board: Board(0),
                    is_terminal: true,
                });
            }
            break;
        } else {
            if hist.len() >= n_step {
                let (after_0, _) = hist.pop_front().unwrap();
                let mut sum_r = 0.0f32;
                let mut gp = 1.0f32;
                for &(_, r) in hist.iter() {
                    sum_r += gp * (r as f32);
                    gp *= gamma;
                }
                samples.push(TdSample {
                    after: after_0,
                    sum_r,
                    gamma_pow: gp,
                    bootstrap_board: next,
                    is_terminal: false,
                });
            }
            let bk = FrontierRing::bucket(next);
            if bk > max_bk {
                frontier_adds.push((bk, next));
                max_bk = bk;
            } else if bk >= 10 && (moves % 16 == 0) {
                // Rapidly populate 12k/14k/16k/20k/24k frontier buckets!
                frontier_adds.push((bk, next));
            } else if bk >= 7 && (moves % 64 == 0) {
                // Also enrich mid-high buckets (6144+) with clean 2-ply states!
                frontier_adds.push((bk, next));
            }
            b = next;
        }
    }

    ScoutOutput {
        samples,
        sib_samples,
        term_afters: tail.into_iter().collect(),
        frontier_adds,
        moves,
        score,
        from_frontier,
    }
}

/// High-throughput pure-DL Fresh Double-Q `n`-Step Afterstate TD + Frontier Restart.
/// Recomputes fresh Double-Q Bellman targets on EVERY mini-batch (zero stale frozen targets,
/// zero MC explosion, ~1.5M–2.5M moves/min across all CPU cores!).
pub fn run_relnet_td(cfg: &RelTdConfig) -> std::io::Result<RelNet> {
    fs::create_dir_all(&cfg.out_dir)?;
    let metrics_path = cfg.out_dir.join("metrics.csv");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&metrics_path)?;
        writeln!(
            f,
            "moves,updates,train_secs,abs_loss,mean_v,frontier_top,ply,{}",
            EvalSummary::csv_header()
        )?;
    }

    let mut rng = ChaCha12Rng::seed_from_u64(cfg.seed);
    let mut model = if let Some(ref p) = cfg.resume {
        let m = RelNet::load(p)?;
        println!("Resumed RelNet v2 weights from {}", p.display());
        m
    } else {
        RelNet::new(cfg.net_cfg, &mut rng)
    };
    let mut target_net = model.clone();
    let mut opt = AdamW::new(&model, cfg.lr, cfg.weight_decay, 5.0);
    let mut grads = RelNetGrads::zeros_like(&model);
    let mut frontier = FrontierRing::new();
    let mut replay = TdReplay::new(cfg.replay_cap);
    let mut term_replay = BoardRing::new(60_000);
    let mut high_replay = BoardRing::new(60_000);
    let mut sib_replay = ExitReplay::new(60_000);
    let n_step = cfg.n_step.max(1);

    let num_shards = rayon::current_num_threads().min(12).max(1);
    let mut par = ParallelBatchTrainer::new(
        &model,
        num_shards,
        ((cfg.num_envs * 4).max(cfg.batch_size * 4) / num_shards).max(32),
    );

    println!(
        "=== RelNet v3 Fresh Double-Q {}-Step Afterstate TD (exact={}) | d={} L={} ({} params, {:.1} KB) | gamma={} tau={} clip_dq={} | frontier={:.2} | envs={} bs={} upd/step={} lr={}..{} ===",
        n_step,
        cfg.exact_target,
        model.cfg.d_model,
        model.cfg.n_layers,
        model.param_count(),
        (model.param_count() * 4) as f64 / 1024.0,
        cfg.gamma,
        cfg.ema_tau,
        cfg.clip_double_q,
        cfg.frontier_frac,
        cfg.num_envs,
        cfg.batch_size,
        cfg.updates_per_step,
        cfg.lr,
        cfg.lr_min
    );

    let mut envs: Vec<Board> = (0..cfg.num_envs).map(|_| Board::new(&mut rng)).collect();
    let mut env_max_bk: Vec<usize> = envs.iter().map(|&b| FrontierRing::bucket(b)).collect();
    let mut env_hist: Vec<std::collections::VecDeque<(Board, u32)>> = (0..cfg.num_envs)
        .map(|_| std::collections::VecDeque::with_capacity(n_step + 2))
        .collect();
    let mut env_tail: Vec<std::collections::VecDeque<Board>> = (0..cfg.num_envs)
        .map(|_| std::collections::VecDeque::with_capacity(14))
        .collect();

    let mut col_cands: Vec<Board> = Vec::with_capacity(cfg.num_envs * 4);
    let mut col_vals: Vec<f32> = Vec::with_capacity(cfg.num_envs * 4);
    let mut col_meta: Vec<(usize, u32)> = Vec::with_capacity(cfg.num_envs * 4);
    let mut col_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(cfg.num_envs);

    let mut b_afters: Vec<Board> = Vec::with_capacity(cfg.batch_size);
    let mut b_targets: Vec<f32> = Vec::with_capacity(cfg.batch_size);
    let mut b_samples: Vec<TdSample> = Vec::with_capacity(cfg.batch_size);
    let mut next_cands: Vec<Board> = Vec::with_capacity(cfg.batch_size * 4);
    let mut next_rewards: Vec<u32> = Vec::with_capacity(cfg.batch_size * 4);
    let mut next_vals_m: Vec<f32> = Vec::with_capacity(cfg.batch_size * 4);
    let mut next_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(cfg.batch_size); // (batch_idx, s, e)
    let mut win_afters: Vec<Board> = Vec::with_capacity(cfg.batch_size * 16);
    let mut win_vals_t: Vec<f32> = Vec::with_capacity(cfg.batch_size * 16);
    let mut win_meta: Vec<(usize, u32, f32)> = Vec::with_capacity(cfg.batch_size); // (batch_idx, best_r, best_vm)
    // Buffers for exact zero-variance 1-step Expectimax target mode (`--exact-target true`)
    let mut ex_unique: Vec<Board> = Vec::with_capacity(cfg.batch_size * 32);
    let mut ex_dedup = BoardDedup::new(13);
    let mut ex_refs: Vec<(u32, u32)> = Vec::with_capacity(cfg.batch_size * 48);
    let mut ex_spans: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(cfg.batch_size * 16);
    let mut ex_vals_m: Vec<f32> = Vec::with_capacity(cfg.batch_size * 32);
    let mut ex_win_dedup = BoardDedup::new(12);
    let mut ex_win_meta: Vec<(usize, f64, u32, f64, u32)> = Vec::with_capacity(cfg.batch_size * 16);
    let mut sib_boards: Vec<Board> = Vec::with_capacity(256);
    let mut sib_targets: Vec<f32> = Vec::with_capacity(256);
    let mut sib_groups: Vec<(usize, usize)> = Vec::with_capacity(64);

    let mut total_moves = 0u64;
    let mut total_updates = 0u64;
    let mut total_episodes = 0u64;
    let mut train_secs = 0.0f64;
    let mut next_eval_secs = cfg.eval_every_secs;
    let mut next_scout_secs = if cfg.scout_games > 0 && cfg.scout_every_secs > 0.0 {
        if cfg.resume.is_some() { 0.0 } else { cfg.scout_every_secs }
    } else {
        f64::INFINITY
    };
    let mut best_mean = f64::NEG_INFINITY;
    let mut best_2ply = f64::NEG_INFINITY;
    let mut last_loss = 0.0f32;
    let mut last_sib_loss = 0.0f32;
    let mut last_mean_v = 0.0f32;

    let flush_terminal = |hist: &mut std::collections::VecDeque<(Board, u32)>,
                          replay: &mut TdReplay,
                          gamma: f32| {
        while let Some((after_i, _)) = hist.pop_front() {
            let mut sum_r = 0.0f32;
            let mut gp = 1.0f32;
            for &(_, r) in hist.iter() {
                sum_r += gp * (r as f32);
                gp *= gamma;
            }
            replay.push(TdSample {
                after: after_i,
                sum_r,
                gamma_pow: 0.0,
                bootstrap_board: Board(0),
                is_terminal: true,
            });
        }
    };

    let flush_bootstrap = |hist: &mut std::collections::VecDeque<(Board, u32)>,
                           boot_board: Board,
                           replay: &mut TdReplay,
                           gamma: f32| {
        while let Some((after_i, _)) = hist.pop_front() {
            let mut sum_r = 0.0f32;
            let mut gp = 1.0f32;
            for &(_, r) in hist.iter() {
                sum_r += gp * (r as f32);
                gp *= gamma;
            }
            replay.push(TdSample {
                after: after_i,
                sum_r,
                gamma_pow: gp,
                bootstrap_board: boot_board,
                is_terminal: false,
            });
        }
    };

    let warmup_min = (cfg.batch_size * 16).min(cfg.replay_cap / 2).max(cfg.batch_size);

    loop {
        let step_t0 = Instant::now();

        // 1. Collect 1 batched 1-ply step across `num_envs` parallel boards (12-core parallel forward!).
        col_cands.clear();
        col_meta.clear();
        col_ranges.clear();

        for e in 0..cfg.num_envs {
            let b = envs[e];
            let start = col_cands.len();
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    col_cands.push(after);
                    col_meta.push((e, reward));
                }
            }
            let end = col_cands.len();
            if end == start {
                flush_terminal(&mut env_hist[e], &mut replay, cfg.gamma);
                while let Some(tb) = env_tail[e].pop_front() {
                    term_replay.push(tb);
                }
                total_episodes += 1;
                let nb = if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                    frontier.sample_linear(&mut rng).unwrap_or_else(|| Board::new(&mut rng))
                } else {
                    Board::new(&mut rng)
                };
                envs[e] = nb;
                env_max_bk[e] = FrontierRing::bucket(nb);
            } else {
                col_ranges.push((e, start, end));
            }
        }

        if !col_cands.is_empty() {
            col_vals.resize(col_cands.len(), 0.0);
            par.forward_values(&model, &col_cands, &mut col_vals);

            for &(e, start, end) in &col_ranges {
                let mut best_i = start;
                let mut best_q = f32::NEG_INFINITY;
                for i in start..end {
                    let q = col_meta[i].1 as f32 + cfg.gamma * col_vals[i];
                    if q > best_q {
                        best_q = q;
                        best_i = i;
                    }
                }
                let (chosen, was_greedy) = if cfg.epsilon > 0.0 && rng.gen_bool(cfg.epsilon) {
                    let r = rng.gen_range(start..end);
                    (r, r == best_i)
                } else {
                    (best_i, true)
                };

                // Cut n-step trace cleanly before an exploratory non-greedy move.
                if !was_greedy && !env_hist[e].is_empty() {
                    flush_bootstrap(&mut env_hist[e], envs[e], &mut replay, cfg.gamma);
                }

                let after = col_cands[chosen];
                let reward = col_meta[chosen].1;
                env_hist[e].push_back((after, reward));
                if env_tail[e].len() >= 12 {
                    env_tail[e].pop_front();
                }
                env_tail[e].push_back(after);
                let high_min_bk = frontier.top_bucket().saturating_sub(3).max(6);
                if FrontierRing::bucket(after) >= high_min_bk {
                    high_replay.push(after);
                }

                let mut next = after;
                next.spawn(&mut rng);
                total_moves += 1;

                if next.is_terminal() {
                    flush_terminal(&mut env_hist[e], &mut replay, cfg.gamma);
                    while let Some(tb) = env_tail[e].pop_front() {
                        term_replay.push(tb);
                    }
                    total_episodes += 1;
                    let nb = if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                        frontier.sample_linear(&mut rng).unwrap_or_else(|| Board::new(&mut rng))
                    } else {
                        Board::new(&mut rng)
                    };
                    envs[e] = nb;
                    env_max_bk[e] = FrontierRing::bucket(nb);
                } else {
                    if env_hist[e].len() >= n_step {
                        let (after_0, _) = env_hist[e].pop_front().unwrap();
                        let mut sum_r = 0.0f32;
                        let mut gp = 1.0f32;
                        for &(_, r) in env_hist[e].iter() {
                            sum_r += gp * (r as f32);
                            gp *= cfg.gamma;
                        }
                        replay.push(TdSample {
                            after: after_0,
                            sum_r,
                            gamma_pow: gp,
                            bootstrap_board: next,
                            is_terminal: false,
                        });
                    }
                    if cfg.frontier_frac > 0.0 {
                        let bk = FrontierRing::bucket(next);
                        if bk > env_max_bk[e] {
                            frontier.push(bk, next);
                            env_max_bk[e] = bk;
                        }
                    }
                    envs[e] = next;
                }
            }
        }

        // 2. Fresh Double-Q n-step Bellman updates (12-core parallel!).
        if replay.len() >= warmup_min {
            let prog = (train_secs / cfg.max_secs).clamp(0.0, 1.0) as f32;
            opt.lr = cfg.lr_min
                + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + (std::f32::consts::PI * prog).cos());

            for _ in 0..cfg.updates_per_step {
                b_afters.clear();
                b_targets.clear();

                if cfg.exact_target {
                    // Exact 1-step Expectimax Bellman Optimality Target (ZERO spawn variance!)
                    ex_unique.clear();
                    ex_dedup.clear();
                    ex_refs.clear();
                    ex_spans.clear();

                    let n_term = if term_replay.len() >= 128 {
                        cfg.batch_size / 4
                    } else {
                        0
                    };
                    let n_high = if high_replay.len() >= 128 {
                        cfg.batch_size / 4
                    } else {
                        0
                    };
                    for idx in 0..cfg.batch_size {
                        let after = if idx < n_term {
                            term_replay.items[rng.gen_range(0..term_replay.len())]
                        } else if idx < n_term + n_high {
                            high_replay.items[rng.gen_range(0..high_replay.len())]
                        } else {
                            replay.items[rng.gen_range(0..replay.len())].after
                        };
                        b_afters.push(after);
                        b_targets.push(0.0);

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
                                let ls = ex_refs.len();
                                for d2 in Direction::ALL {
                                    if let Some((a2, r2)) = child.slide(d2) {
                                        let uid = ex_dedup.intern(a2, &mut ex_unique);
                                        ex_refs.push((uid, r2));
                                    }
                                }
                                let le = ex_refs.len();
                                if le > ls {
                                    ex_spans.push((idx, prob, ls, le));
                                }
                            }
                        }
                    }

                    if !ex_unique.is_empty() {
                        ex_vals_m.resize(ex_unique.len(), 0.0);
                        par.forward_values(&model, &ex_unique, &mut ex_vals_m);

                        win_afters.clear();
                        ex_win_dedup.clear();
                        ex_win_meta.clear();
                        for &(b_idx, prob, ls, le) in &ex_spans {
                            let mut best_q = f64::NEG_INFINITY;
                            let mut best_uid = 0u32;
                            let mut best_r2 = 0u32;
                            let mut best_vm = 0.0f64;
                            for &(uid, r2) in &ex_refs[ls..le] {
                                let vm = ex_vals_m[uid as usize] as f64;
                                let q = r2 as f64 + (cfg.gamma as f64) * vm;
                                if q > best_q {
                                    best_q = q;
                                    best_uid = uid;
                                    best_r2 = r2;
                                    best_vm = vm;
                                }
                            }
                            let wid = ex_win_dedup.intern(ex_unique[best_uid as usize], &mut win_afters);
                            ex_win_meta.push((b_idx, prob, best_r2, best_vm, wid));
                        }

                        win_vals_t.resize(win_afters.len(), 0.0);
                        par.forward_values(&target_net, &win_afters, &mut win_vals_t);

                        for &(b_idx, prob, r2, vm, wid) in &ex_win_meta {
                            let vt = win_vals_t[wid as usize] as f64;
                            let v_boot = if cfg.clip_double_q {
                                vm.min(vt).max(0.0)
                            } else {
                                vt.max(0.0)
                            };
                            let q = (r2 as f64 + (cfg.gamma as f64) * v_boot).max(0.0);
                            b_targets[b_idx] += (prob * q) as f32;
                        }
                    }
                } else {
                    b_samples.clear();
                    next_cands.clear();
                    next_rewards.clear();
                    next_spans.clear();

                    for idx in 0..cfg.batch_size {
                        let smp = replay.items[rng.gen_range(0..replay.len())];
                        b_afters.push(smp.after);
                        b_targets.push(smp.sum_r);
                        b_samples.push(smp);

                        if !smp.is_terminal {
                            let s = next_cands.len();
                            for dir in Direction::ALL {
                                if let Some((a_next, r_next)) = smp.bootstrap_board.slide(dir) {
                                    next_cands.push(a_next);
                                    next_rewards.push(r_next);
                                }
                            }
                            let e = next_cands.len();
                            if e > s {
                                next_spans.push((idx, s, e));
                            }
                        }
                    }

                    if !next_cands.is_empty() {
                        // Double-Q: select argmax move with `model`, evaluate value with `target_net`!
                        next_vals_m.resize(next_cands.len(), 0.0);
                        par.forward_values(&model, &next_cands, &mut next_vals_m);

                        win_afters.clear();
                        win_meta.clear();
                        for &(b_idx, s, e) in &next_spans {
                            let mut best_i = s;
                            let mut best_q = f32::NEG_INFINITY;
                            for i in s..e {
                                let q = next_rewards[i] as f32 + cfg.gamma * next_vals_m[i];
                                if q > best_q {
                                    best_q = q;
                                    best_i = i;
                                }
                            }
                            win_afters.push(next_cands[best_i]);
                            win_meta.push((b_idx, next_rewards[best_i], next_vals_m[best_i]));
                        }

                        win_vals_t.resize(win_afters.len(), 0.0);
                        par.forward_values(&target_net, &win_afters, &mut win_vals_t);

                        for (k, &(b_idx, best_r, best_vm)) in win_meta.iter().enumerate() {
                            let vt = win_vals_t[k];
                            let v_boot = if cfg.clip_double_q {
                                best_vm.min(vt).max(0.0)
                            } else {
                                vt.max(0.0)
                            };
                            let q_boot = best_r as f32 + cfg.gamma * v_boot;
                            b_targets[b_idx] += b_samples[b_idx].gamma_pow * q_boot;
                        }
                    }
                }

                let (al, mv) =
                    par.forward_backward_flat(&model, &b_afters, &b_targets, &mut grads);
                last_loss = al;
                last_mean_v = mv;
                opt.step(&mut model, &grads);
                target_net.ema_update_from(&model, cfg.ema_tau);
                total_updates += 1;

                // Interleave 1-in-4 zero-sum 2-ply Scout Sibling Distillation updates:
                // sharpens 1-ply within-board move ranking to match exact 2-ply Expectimax
                // without ever dragging mean V backward!
                if cfg.sib_distill && total_updates % 4 == 0 && sib_replay.len() >= 1024 {
                    sib_boards.clear();
                    sib_targets.clear();
                    sib_groups.clear();
                    for _ in 0..64 {
                        let smp = sib_replay.items[rng.gen_range(0..sib_replay.len())];
                        let s0 = sib_boards.len();
                        let m = smp.n_sibs as usize;
                        for i in 0..m {
                            sib_boards.push(smp.boards[i]);
                            sib_targets.push(smp.targets[i]);
                        }
                        sib_groups.push((s0, sib_boards.len()));
                    }
                    let (_, sl, _) = par.forward_backward_weighted(
                        &model,
                        &sib_boards,
                        &sib_targets,
                        &sib_groups,
                        &mut grads,
                        0.0,
                    );
                    last_sib_loss = sl;
                    opt.step(&mut model, &grads);
                    target_net.ema_update_from(&model, cfg.ema_tau);
                }
            }
        }

        train_secs += step_t0.elapsed().as_secs_f64();

        // Periodic 2-Ply Frontier Scout burst: injects 8k/16k/24k boards & expert trajectories!
        if train_secs >= next_scout_secs && train_secs < cfg.max_secs {
            let scout_t0 = Instant::now();
            let starts: Vec<(Board, bool, u64)> = (0..cfg.scout_games)
                .map(|i| {
                    let s = rng.gen_range(0..=u64::MAX);
                    if i % 2 == 1 {
                        if let Some(fb) = frontier.sample(&mut rng) {
                            return (fb, true, s);
                        }
                    }
                    (Board::new(&mut rng), false, s)
                })
                .collect();
            let outs: Vec<ScoutOutput> = starts
                .into_par_iter()
                .map(|(sb, is_fr, s)| {
                    run_scout_2ply_episode(&target_net, sb, is_fr, cfg.gamma, n_step, s)
                })
                .collect();
            let mut s_moves = 0u64;
            let mut s_fr_adds = 0usize;
            let mut s_fresh_sum = 0u64;
            let mut s_fresh_cnt = 0u64;
            for out in outs {
                s_moves += out.moves;
                total_moves += out.moves;
                total_episodes += 1;
                if !out.from_frontier {
                    s_fresh_sum += out.score as u64;
                    s_fresh_cnt += 1;
                }
                s_fr_adds += out.frontier_adds.len();
                for (bk, bd) in out.frontier_adds {
                    frontier.push(bk, bd);
                }
                let scout_high_bk = frontier.top_bucket().saturating_sub(3).max(6);
                for smp in out.samples {
                    if FrontierRing::bucket(smp.after) >= scout_high_bk {
                        high_replay.push(smp.after);
                    }
                    replay.push(smp);
                }
                for tb in out.term_afters {
                    term_replay.push(tb);
                }
                for ss in out.sib_samples {
                    sib_replay.push(ss);
                }
            }
            let scout_dt = scout_t0.elapsed().as_secs_f64();
            train_secs += scout_dt;
            let fresh_avg = if s_fresh_cnt > 0 {
                s_fresh_sum as f64 / s_fresh_cnt as f64
            } else {
                0.0
            };
            println!(
                "   [2-ply scout @ {:.0}s] {} games ({}k moves, {} frontier adds) in {:.1}s | fresh2ply={:.0} | frontier_top={}",
                train_secs,
                cfg.scout_games,
                s_moves / 1000,
                s_fr_adds,
                scout_dt,
                fresh_avg,
                frontier.top_threshold()
            );
            while next_scout_secs <= train_secs {
                next_scout_secs += cfg.scout_every_secs;
            }
        }

        let done = train_secs >= cfg.max_secs;
        if train_secs >= next_eval_secs || done {
            // Evaluate the smooth EMA `target_net` for rock-solid, low-jitter performance.
            let ev = eval_relnet_1ply(&target_net, cfg.eval_games, 400_000_000);
            let top_thr = frontier.top_threshold();
            let label = format!("t={:3.0}s u={} V={:.0}", train_secs, total_updates, last_mean_v);
            ev.print_line(&label);
            println!(
                "   ep={} moves={}k loss={:.4} sib={:.4} lr={:.5} frontier_top={}",
                total_episodes,
                total_moves / 1000,
                last_loss,
                last_sib_loss,
                opt.lr,
                top_thr
            );
            let mut f = OpenOptions::new().append(true).open(&metrics_path)?;
            writeln!(
                f,
                "{},{},{:.3},{:.5},{:.1},{},1,{}",
                total_moves,
                total_updates,
                train_secs,
                last_loss,
                last_mean_v,
                top_thr,
                ev.to_csv_row(&label)
            )?;
            if cfg.eval_2ply_games > 0 {
                let ev2 = eval_relnet_2ply(&target_net, cfg.eval_2ply_games, 410_000_000);
                let l2 = format!("  -> 2-ply ({:3.0}s)", train_secs);
                ev2.print_line(&l2);
                writeln!(
                    f,
                    "{},{},{:.3},{:.5},{:.1},{},2,{}",
                    total_moves,
                    total_updates,
                    train_secs,
                    last_loss,
                    last_mean_v,
                    top_thr,
                    ev2.to_csv_row(&l2)
                )?;
                if ev2.mean_score > best_2ply {
                    best_2ply = ev2.mean_score;
                    target_net.save(&cfg.out_dir.join("best_2ply.bin"))?;
                }
            }
            if ev.mean_score > best_mean {
                best_mean = ev.mean_score;
                target_net.save(&cfg.out_dir.join("best.bin"))?;
            }
            while next_eval_secs <= train_secs {
                next_eval_secs += cfg.eval_every_secs;
            }
        }

        if done {
            break;
        }
    }

    model.save(&cfg.out_dir.join("latest.bin"))?;
    target_net.save(&cfg.out_dir.join("ema_latest.bin"))?;
    println!(
        "Finished RelNet v2 TD: {} ep, {} moves, {} updates in {:.2}s ({:.1}k moves/min)",
        total_episodes,
        total_moves,
        total_updates,
        train_secs,
        (total_moves as f64 / train_secs) * 60.0 / 1e3
    );
    Ok(model)
}
