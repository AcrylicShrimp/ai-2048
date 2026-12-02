//! Evaluators (1-ply, 2-ply, 3-ply), Capacity Diagnostic Probe, and Pure From-Scratch
//! 12-Core Fresh Double-Q n-Step Afterstate TD + Frontier Restart + 2-Ply Scout trainer for `GridNet`.

use crate::engine::{Board, Direction};
use crate::eval::EvalSummary;
use crate::gridnet::{
    GridAdamW, GridCache, GridGrads, GridNet, GridNetConfig, ParallelGridTrainer, apply_d4_board,
};
use crate::ntuple::NTupleModel;
use crate::search::AfterstateEvaluator;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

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

// ---- Batched 1-Ply, 2-Ply, and 3-Ply Evaluators ----

pub fn eval_grid_1ply(model: &GridNet, num_games: usize, base_seed: u64) -> EvalSummary {
    let t0 = Instant::now();
    let mut rngs: Vec<ChaCha12Rng> = (0..num_games)
        .map(|i| ChaCha12Rng::seed_from_u64(base_seed + i as u64))
        .collect();
    let mut boards: Vec<Board> = rngs.iter_mut().map(Board::new).collect();
    let mut scores = vec![0u32; num_games];
    let mut moves = vec![0u32; num_games];
    let mut alive: Vec<usize> = (0..num_games).collect();

    let mut cand_boards = Vec::with_capacity(num_games * 4);
    let mut cand_vals = Vec::with_capacity(num_games * 4);
    let mut cand_meta: Vec<(usize, u32)> = Vec::with_capacity(num_games * 4);
    let mut game_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(num_games);
    let shards = rayon::current_num_threads().min(12).max(1);
    let mut par = ParallelGridTrainer::new(model, shards, ((num_games * 4) / shards).max(16));
    let mut total_evals = 0u64;

    while !alive.is_empty() {
        cand_boards.clear();
        cand_meta.clear();
        game_ranges.clear();
        for &g in &alive {
            let b = boards[g];
            let s = cand_boards.len();
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    cand_boards.push(after);
                    cand_meta.push((g, reward));
                }
            }
            let e = cand_boards.len();
            if e > s {
                game_ranges.push((g, s, e));
            }
        }
        if cand_boards.is_empty() {
            break;
        }
        total_evals += cand_boards.len() as u64;
        cand_vals.resize(cand_boards.len(), 0.0);
        par.forward_values(model, &cand_boards, &mut cand_vals);

        alive.clear();
        for &(g, s, e) in &game_ranges {
            let mut best_i = s;
            let mut best_q = f32::NEG_INFINITY;
            for i in s..e {
                let q = cand_meta[i].1 as f32 + cand_vals[i];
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

pub fn eval_grid_2ply(model: &GridNet, num_games: usize, base_seed: u64) -> EvalSummary {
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
            let mut dedup = BoardDedup::new(11);
            let mut leaf_refs: Vec<(u32, u32)> = Vec::with_capacity(512);
            let mut spawn_spans: Vec<(usize, f64, usize, usize)> = Vec::with_capacity(128);
            let mut cache = GridCache::new(model.cfg, 512);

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
                    model.forward_into_cache(&unique_leaves, &mut cache);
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

pub fn eval_grid_3ply(
    model: &GridNet,
    num_games: usize,
    min_prob: f64,
    base_seed: u64,
) -> EvalSummary {
    struct Move2Node {
        rew2: u32,
        s2_start: u32,
        s2_end: u32,
        pruned_prob: f64,
        fallback_uid: u32,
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
            let mut dedup = BoardDedup::new(14);
            let mut leaf3_refs: Vec<(u32, u32)> = Vec::with_capacity(4096);
            let mut spawn2_nodes: Vec<Spawn2Node> = Vec::with_capacity(2048);
            let mut move2_nodes: Vec<Move2Node> = Vec::with_capacity(512);
            let mut spawn1_nodes: Vec<Spawn1Node> = Vec::with_capacity(128);
            let mut cache = GridCache::new(model.cfg, 2048);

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
                    model.forward_into_cache(&unique_leaves, &mut cache);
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

// ---- Capacity Diagnostic Probe (Strictly for Architecture Verification!) ----

pub fn run_grid_probe(
    teacher_path: &Path,
    cfg: GridNetConfig,
    samples: usize,
    steps: usize,
    batch_size: usize,
    lr: f32,
    seed: u64,
) -> std::io::Result<()> {
    let t0 = Instant::now();
    let teacher = NTupleModel::load_weights(teacher_path, false)?;
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut parent_groups: Vec<Vec<(Board, f32)>> = Vec::with_capacity(samples / 3);
    let mut total_boards = 0usize;
    let mut g_seed = seed * 10007;

    while total_boards < samples {
        let mut grng = ChaCha12Rng::seed_from_u64(g_seed);
        g_seed += 1;
        let mut b = Board::new(&mut grng);
        loop {
            let mut best: Option<(Board, f32)> = None;
            let mut legal: Vec<(Board, f32)> = Vec::with_capacity(4);
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    let v = teacher.evaluate(after);
                    let q = reward as f32 + v;
                    legal.push((after, v.max(0.0)));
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

    let val_groups = parent_groups.split_off(parent_groups.len().saturating_sub(1000));
    let parents_per_batch = (batch_size / 3).max(16);

    let mut mrng = ChaCha12Rng::seed_from_u64(seed ^ 0x5555_AAAA);
    let mut model = GridNet::new(cfg, &mut mrng);
    let mut opt = GridAdamW::new(&model, lr, 1e-4, 5.0);
    let mut grads = GridGrads::zeros_like(&model);
    let shards = rayon::current_num_threads().min(12).max(1);
    let mut par = ParallelGridTrainer::new(&model, shards, ((parents_per_batch * 4) / shards).max(16));

    println!(
        "\n--- GridNet Capacity Probe (C={}, L={}, {} params, {:.1} KB) | {} boards | {} steps ---",
        cfg.channels,
        cfg.n_blocks,
        model.param_count(),
        (model.param_count() * 4) as f64 / 1024.0,
        total_boards,
        steps
    );

    let mut b_boards = Vec::with_capacity(parents_per_batch * 4);
    let mut b_targets = Vec::with_capacity(parents_per_batch * 4);
    let mut b_groups = Vec::with_capacity(parents_per_batch);

    let train_t0 = Instant::now();
    let mut total_seen = 0usize;
    let eval_stride = (steps / 5).max(1);

    for step in 1..=steps {
        let prog = (step as f32) / (steps as f32);
        opt.lr = lr * (0.05 + 0.475 * (1.0 + (std::f32::consts::PI * prog).cos()));

        b_boards.clear();
        b_targets.clear();
        b_groups.clear();
        for _ in 0..parents_per_batch {
            let grp = &parent_groups[mrng.gen_range(0..parent_groups.len())];
            let sym = mrng.gen_range(0..8usize);
            let s = b_boards.len();
            for &(bd, tv) in grp {
                b_boards.push(apply_d4_board(bd, sym));
                b_targets.push(tv);
            }
            b_groups.push((s, b_boards.len()));
        }
        total_seen += b_boards.len();
        let (al, sl, _) =
            par.forward_backward_grouped(&model, &b_boards, &b_targets, &b_groups, &mut grads, 1.0);
        opt.step(&mut model, &grads);

        if step % eval_stride == 0 || step == steps {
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
            let mut vvals = vec![0.0f32; vb.len()];
            par.forward_values(&model, &vb, &mut vvals);
            let mut top1_ok = 0usize;
            let mut mae = 0.0f64;
            for i in 0..vb.len() {
                mae += (vvals[i] as f64 - vt[i] as f64).abs();
            }
            mae /= vb.len().max(1) as f64;
            for &(s, e) in &vg {
                let t_best = (s..e).max_by(|&a, &b| vt[a].total_cmp(&vt[b])).unwrap();
                let p_best = (s..e).max_by(|&a, &b| vvals[a].total_cmp(&vvals[b])).unwrap();
                if t_best == p_best {
                    top1_ok += 1;
                }
            }
            let acc = 100.0 * (top1_ok as f64) / (vg.len().max(1) as f64);
            let bps = total_seen as f64 / train_t0.elapsed().as_secs_f64();
            let ev1 = eval_grid_1ply(&model, 64, 300_000_000);
            ev1.print_line(&format!("s={step} top1={acc:.1}% mae={mae:.0}"));
            println!(
                "   loss=({al:.2},{sl:.2}) lr={:.5} throughput={:.0}k/s",
                opt.lr,
                bps / 1e3
            );
        }
    }
    let ev2 = eval_grid_2ply(&model, 16, 310_000_000);
    ev2.print_line("  -> 2-ply PROBE");
    println!("Total probe time: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

// ---- Pure From-Scratch RL: 12-Core Fresh Double-Q n-Step Afterstate TD + Frontier + 2-Ply Scouts ----

const GRID_THRESHOLDS: [u32; 16] = [
    0, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576,
    32768,
];
const GRID_MAX_BUCKETS: usize = GRID_THRESHOLDS.len();
const GRID_BUCKET_CAP: usize = 4096;

struct FrontierRing {
    buckets: Vec<Vec<Board>>,
    cursors: Vec<usize>,
}

impl FrontierRing {
    fn new() -> Self {
        Self {
            buckets: (0..GRID_MAX_BUCKETS)
                .map(|_| Vec::with_capacity(GRID_BUCKET_CAP))
                .collect(),
            cursors: vec![0; GRID_MAX_BUCKETS],
        }
    }

    fn bucket(b: Board) -> usize {
        let s = b.tile_sum();
        let mut bk = 0;
        for (i, &thr) in GRID_THRESHOLDS.iter().enumerate() {
            if s >= thr {
                bk = i;
            } else {
                break;
            }
        }
        bk
    }

    fn push(&mut self, bucket: usize, b: Board) {
        if bucket == 0 || bucket >= GRID_MAX_BUCKETS {
            return;
        }
        let v = &mut self.buckets[bucket];
        if v.len() < GRID_BUCKET_CAP {
            v.push(b);
        } else {
            let c = self.cursors[bucket];
            v[c] = b;
            self.cursors[bucket] = (c + 1) % GRID_BUCKET_CAP;
        }
    }

    fn sample_linear(&self, rng: &mut impl Rng) -> Option<Board> {
        let mut total_w = 0usize;
        for b in 1..GRID_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                total_w += b;
            }
        }
        if total_w == 0 {
            return None;
        }
        let mut pick = rng.gen_range(0..total_w);
        for b in 1..GRID_MAX_BUCKETS {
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

    fn sample_quad(&self, rng: &mut impl Rng) -> Option<Board> {
        let mut total_w = 0usize;
        for b in 1..GRID_MAX_BUCKETS {
            if self.buckets[b].len() >= 16 {
                total_w += b * b;
            }
        }
        if total_w == 0 {
            return None;
        }
        let mut pick = rng.gen_range(0..total_w);
        for b in 1..GRID_MAX_BUCKETS {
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

    fn top_threshold(&self) -> u32 {
        for b in (1..GRID_MAX_BUCKETS).rev() {
            if self.buckets[b].len() >= 16 {
                return GRID_THRESHOLDS[b];
            }
        }
        0
    }
}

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
pub struct GridTdConfig {
    pub out_dir: PathBuf,
    pub resume: Option<PathBuf>,
    pub net_cfg: GridNetConfig,
    pub lr: f32,
    pub lr_min: f32,
    pub weight_decay: f32,
    pub gamma: f32,
    pub n_step: usize,
    pub ema_tau: f32,
    pub clip_double_q: bool,
    pub epsilon: f64,
    pub frontier_frac: f64,
    pub scout_games: usize,
    pub scout_every_secs: f64,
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

struct ScoutOutput {
    samples: Vec<TdSample>,
    frontier_adds: Vec<(usize, Board)>,
    moves: u64,
    score: u32,
    from_frontier: bool,
}

fn run_grid_scout_2ply(
    model: &GridNet,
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
    let mut cache = GridCache::new(model.cfg, 512);
    let mut hist: VecDeque<(Board, u32)> = VecDeque::with_capacity(n_step + 2);
    let mut samples: Vec<TdSample> = Vec::with_capacity(2048);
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
            model.forward_into_cache(&unique_leaves, &mut cache);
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

        let (after, reward) = root_moves[best_slot];
        hist.push_back((after, reward));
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
                frontier_adds.push((bk, next));
            } else if bk >= 7 && (moves % 64 == 0) {
                frontier_adds.push((bk, next));
            }
            b = next;
        }
    }

    ScoutOutput {
        samples,
        frontier_adds,
        moves,
        score,
        from_frontier,
    }
}

pub fn run_grid_td(cfg: &GridTdConfig) -> std::io::Result<GridNet> {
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
        let m = GridNet::load(p)?;
        println!("Resumed GridNet weights from {}", p.display());
        m
    } else {
        GridNet::new(cfg.net_cfg, &mut rng)
    };
    let mut target_net = model.clone();
    let mut opt = GridAdamW::new(&model, cfg.lr, cfg.weight_decay, 5.0);
    let mut grads = GridGrads::zeros_like(&model);
    let mut frontier = FrontierRing::new();
    let mut replay = TdReplay::new(cfg.replay_cap);
    let n_step = cfg.n_step.max(1);

    let shards = rayon::current_num_threads().min(12).max(1);
    let mut par = ParallelGridTrainer::new(
        &model,
        shards,
        ((cfg.num_envs * 4).max(cfg.batch_size * 4) / shards).max(32),
    );

    println!(
        "=== GridNet Pure-RL Double-Q {}-Step Afterstate TD | C={} L={} ({} params, {:.1} KB) | gamma={} tau={} clip_dq={} | frontier={:.2} | envs={} bs={} lr={}..{} ===",
        n_step,
        model.cfg.channels,
        model.cfg.n_blocks,
        model.param_count(),
        (model.param_count() * 4) as f64 / 1024.0,
        cfg.gamma,
        cfg.ema_tau,
        cfg.clip_double_q,
        cfg.frontier_frac,
        cfg.num_envs,
        cfg.batch_size,
        cfg.lr,
        cfg.lr_min
    );

    let mut envs: Vec<Board> = (0..cfg.num_envs).map(|_| Board::new(&mut rng)).collect();
    let mut env_max_bk: Vec<usize> = envs.iter().map(|&b| FrontierRing::bucket(b)).collect();
    let mut env_hist: Vec<VecDeque<(Board, u32)>> = (0..cfg.num_envs)
        .map(|_| VecDeque::with_capacity(n_step + 2))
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
    let mut next_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(cfg.batch_size);
    let mut win_afters: Vec<Board> = Vec::with_capacity(cfg.batch_size);
    let mut win_vals_t: Vec<f32> = Vec::with_capacity(cfg.batch_size);
    let mut win_meta: Vec<(usize, u32, f32)> = Vec::with_capacity(cfg.batch_size);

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
    let mut last_mean_v = 0.0f32;

    let flush_terminal = |hist: &mut VecDeque<(Board, u32)>, replay: &mut TdReplay, gamma: f32| {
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

    let flush_bootstrap = |hist: &mut VecDeque<(Board, u32)>,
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

        col_cands.clear();
        col_meta.clear();
        col_ranges.clear();
        for e in 0..cfg.num_envs {
            let b = envs[e];
            let s = col_cands.len();
            for dir in Direction::ALL {
                if let Some((after, reward)) = b.slide(dir) {
                    col_cands.push(after);
                    col_meta.push((e, reward));
                }
            }
            let end = col_cands.len();
            if end == s {
                flush_terminal(&mut env_hist[e], &mut replay, cfg.gamma);
                total_episodes += 1;
                let nb = if cfg.frontier_frac > 0.0 && rng.gen_bool(cfg.frontier_frac) {
                    frontier.sample_linear(&mut rng).unwrap_or_else(|| Board::new(&mut rng))
                } else {
                    Board::new(&mut rng)
                };
                envs[e] = nb;
                env_max_bk[e] = FrontierRing::bucket(nb);
            } else {
                col_ranges.push((e, s, end));
            }
        }

        if !col_cands.is_empty() {
            col_vals.resize(col_cands.len(), 0.0);
            par.forward_values(&model, &col_cands, &mut col_vals);
            for &(e, s, end) in &col_ranges {
                let mut best_i = s;
                let mut best_q = f32::NEG_INFINITY;
                for i in s..end {
                    let q = col_meta[i].1 as f32 + cfg.gamma * col_vals[i];
                    if q > best_q {
                        best_q = q;
                        best_i = i;
                    }
                }
                let (chosen, was_greedy) = if cfg.epsilon > 0.0 && rng.gen_bool(cfg.epsilon) {
                    let r = rng.gen_range(s..end);
                    (r, r == best_i)
                } else {
                    (best_i, true)
                };
                if !was_greedy && !env_hist[e].is_empty() {
                    flush_bootstrap(&mut env_hist[e], envs[e], &mut replay, cfg.gamma);
                }

                let after = col_cands[chosen];
                let reward = col_meta[chosen].1;
                env_hist[e].push_back((after, reward));

                let mut next = after;
                next.spawn(&mut rng);
                total_moves += 1;

                if next.is_terminal() {
                    flush_terminal(&mut env_hist[e], &mut replay, cfg.gamma);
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

        if replay.len() >= warmup_min {
            let prog = (train_secs / cfg.max_secs).clamp(0.0, 1.0) as f32;
            opt.lr = cfg.lr_min
                + 0.5 * (cfg.lr - cfg.lr_min) * (1.0 + (std::f32::consts::PI * prog).cos());

            for _ in 0..cfg.updates_per_step {
                b_afters.clear();
                b_targets.clear();
                b_samples.clear();
                next_cands.clear();
                next_rewards.clear();
                next_spans.clear();

                for idx in 0..cfg.batch_size {
                    let smp = replay.items[rng.gen_range(0..replay.len())];
                    let sym = rng.gen_range(0..8usize);
                    b_afters.push(apply_d4_board(smp.after, sym));
                    b_targets.push(smp.sum_r);
                    b_samples.push(smp);

                    if !smp.is_terminal {
                        let boot = apply_d4_board(smp.bootstrap_board, sym);
                        let s = next_cands.len();
                        for dir in Direction::ALL {
                            if let Some((a_next, r_next)) = boot.slide(dir) {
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

                let (al, mv) = par.forward_backward_flat(&model, &b_afters, &b_targets, &mut grads);
                last_loss = al;
                last_mean_v = mv;
                opt.step(&mut model, &grads);
                target_net.ema_update_from(&model, cfg.ema_tau);
                total_updates += 1;
            }
        }

        train_secs += step_t0.elapsed().as_secs_f64();

        if train_secs >= next_scout_secs && train_secs < cfg.max_secs {
            let scout_t0 = Instant::now();
            let starts: Vec<(Board, bool, u64)> = (0..cfg.scout_games)
                .map(|i| {
                    let s = rng.gen_range(0..=u64::MAX);
                    if i % 2 == 1 {
                        if let Some(fb) = frontier.sample_quad(&mut rng) {
                            return (fb, true, s);
                        }
                    }
                    (Board::new(&mut rng), false, s)
                })
                .collect();
            let outs: Vec<ScoutOutput> = starts
                .into_par_iter()
                .map(|(sb, is_fr, s)| {
                    run_grid_scout_2ply(&target_net, sb, is_fr, cfg.gamma, n_step, s)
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
                for smp in out.samples {
                    replay.push(smp);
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
            let ev = eval_grid_1ply(&target_net, cfg.eval_games, 400_000_000);
            let top_thr = frontier.top_threshold();
            let label = format!("t={:3.0}s u={} V={:.0}", train_secs, total_updates, last_mean_v);
            ev.print_line(&label);
            println!(
                "   ep={} moves={}k loss={:.4} lr={:.5} frontier_top={}",
                total_episodes,
                total_moves / 1000,
                last_loss,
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
                let ev2 = eval_grid_2ply(&target_net, cfg.eval_2ply_games, 410_000_000);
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
        "Finished GridNet TD: {} ep, {} moves, {} updates in {:.2}s ({:.1}k moves/min)",
        total_episodes,
        total_moves,
        total_updates,
        train_secs,
        (total_moves as f64 / train_secs) * 60.0 / 1e3
    );
    Ok(target_net)
}
