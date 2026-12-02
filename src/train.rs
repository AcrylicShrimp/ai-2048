//! Multi-threaded episode-batch TD(lambda) / Frontier Restart / Exact-Expectation trainer.

use crate::engine::{Board, Direction};
use crate::eval::{EvalSummary, evaluate_parallel};
use crate::ntuple::{LayoutKind, NTupleModel, OptimizerKind, StageScheme};
use crate::search::{AfterstateEvaluator, ExpectimaxSearcher, SearchConfig};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const FRONTIER_BUCKET_STEP: u32 = 2048;
const FRONTIER_MAX_BUCKETS: usize = 20; // up to tile_sum 40,960
const FRONTIER_BUCKET_CAP: usize = 4096;
const FRONTIER_MIN_READY: usize = 32;

/// Ring-buffered bank of real, reachable boards stratified by tile-sum bucket.
struct FrontierBank {
    buckets: Vec<Vec<Board>>,
    cursors: Vec<usize>,
    total_captured: Vec<u64>,
    total_restarts: Vec<u64>,
}

impl FrontierBank {
    fn new() -> Self {
        Self {
            buckets: (0..FRONTIER_MAX_BUCKETS)
                .map(|_| Vec::with_capacity(FRONTIER_BUCKET_CAP))
                .collect(),
            cursors: vec![0; FRONTIER_MAX_BUCKETS],
            total_captured: vec![0; FRONTIER_MAX_BUCKETS],
            total_restarts: vec![0; FRONTIER_MAX_BUCKETS],
        }
    }

    #[inline]
    fn bucket_of(board: Board) -> usize {
        ((board.tile_sum() / FRONTIER_BUCKET_STEP) as usize).min(FRONTIER_MAX_BUCKETS - 1)
    }

    fn push(&mut self, bucket: usize, board: Board) {
        if bucket == 0 || bucket >= FRONTIER_MAX_BUCKETS {
            return;
        }
        let buf = &mut self.buckets[bucket];
        if buf.len() < FRONTIER_BUCKET_CAP {
            buf.push(board);
        } else {
            let c = self.cursors[bucket];
            buf[c] = board;
            self.cursors[bucket] = (c + 1) % FRONTIER_BUCKET_CAP;
        }
        self.total_captured[bucket] += 1;
    }

    /// Samples a starting board from an active bucket >= 1, weighted linearly by bucket index
    /// (focusing compute near the current frontier while keeping intermediate rungs sharp).
    fn sample(&mut self, rng: &mut impl Rng) -> Option<(usize, Board)> {
        let mut total_w = 0usize;
        for b in 1..FRONTIER_MAX_BUCKETS {
            if self.buckets[b].len() >= FRONTIER_MIN_READY {
                total_w += b * b; // quadratic frontier weighting: emphasizes highest struggling buckets
            }
        }
        if total_w == 0 {
            return None;
        }
        let mut pick = rng.gen_range(0..total_w);
        for b in 1..FRONTIER_MAX_BUCKETS {
            if self.buckets[b].len() >= FRONTIER_MIN_READY {
                let w = b * b;
                if pick < w {
                    let buf = &self.buckets[b];
                    let board = buf[rng.gen_range(0..buf.len())];
                    self.total_restarts[b] += 1;
                    return Some((b, board));
                }
                pick -= w;
            }
        }
        None
    }

    fn highest_ready_bucket(&self) -> usize {
        for b in (1..FRONTIER_MAX_BUCKETS).rev() {
            if self.buckets[b].len() >= FRONTIER_MIN_READY {
                return b;
            }
        }
        0
    }

    fn summary_string(&self) -> String {
        let top = self.highest_ready_bucket();
        let active: Vec<String> = (1..=top)
            .filter(|&b| self.total_restarts[b] > 0 || self.buckets[b].len() >= FRONTIER_MIN_READY)
            .map(|b| format!("{}k:{}", b * 2, self.total_restarts[b]))
            .collect();
        format!("top={}k [{}]", top * 2, active.join(" "))
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub out_dir: PathBuf,
    pub layout: LayoutKind,
    pub stages: StageScheme,
    pub optimizer: OptimizerKind,
    pub init_total: f32,
    /// Minimum visits in next stage before promoting weights from parent stage.
    pub promote_after: u64,
    /// TD(lambda) parameter in [0.0, 1.0]. 0.0 = backward TD(0).
    pub lambda: f32,
    /// Epsilon-greedy exploration probability during self-play (default 0.0).
    pub epsilon: f64,
    /// Fraction of each batch restarted from the Frontier Bank (0.0 = disabled).
    pub frontier_frac: f64,
    /// Search depth used during Frontier Restart episodes (1 = 1-ply, 2 = 2-ply expectimax).
    pub frontier_depth: u8,
    /// Minimum tile sum to use Exact 1-step Bellman Expectation backup (0 = disabled).
    pub exact_backup_from: u32,
    /// Number of complete games collected in parallel per update batch.
    pub batch_games: usize,
    /// Stop after at least this many total episodes (0 = ignore).
    pub max_games: u64,
    /// Stop after at least this many training seconds (0.0 = ignore).
    pub max_secs: f64,
    /// Evaluate every N games (0 = disable game-based cadence).
    pub eval_every_games: u64,
    /// Evaluate every S training seconds (0.0 = disable time-based cadence).
    pub eval_every_secs: f64,
    /// Number of held-out games per periodic 1-ply evaluation.
    pub eval_games: usize,
    /// Optional periodic exact 3-ply evaluation games at each eval checkpoint (0 = disabled).
    pub eval_3ply_games: usize,
    /// Base seed for held-out evaluation games.
    pub eval_seed: u64,
    /// Training RNG seed.
    pub train_seed: u64,
    /// Optional 3-ply final evaluation games at end of training.
    pub final_3ply_games: usize,
    /// Save checkpoints (`latest.bin`, `best.bin`).
    pub save_checkpoints: bool,
}

struct StepRecord {
    afterstate: Board,
    reward: u32,
    was_greedy: bool,
    /// Optional exact 1-step Bellman expectation target computed in parallel during collection.
    exact_target: Option<f32>,
}

struct EpisodeOutput {
    traj: Vec<StepRecord>,
    captures: Vec<(usize, Board)>,
}

/// Computes exact 1-step Bellman expectation `E_{spawn}[max_a (r + V(s''))]` from `afterstate`.
#[inline]
fn exact_afterstate_target(model: &NTupleModel, afterstate: Board) -> f32 {
    let mut mask = afterstate.empty_mask();
    let empty = mask.count_ones();
    if empty == 0 {
        return 0.0;
    }
    let inv_empty = 1.0f64 / (empty as f64);
    let p2 = 0.9 * inv_empty;
    let p4 = 0.1 * inv_empty;
    let mut expected = 0.0f64;

    while mask != 0 {
        let pos = mask.trailing_zeros() as usize;
        mask &= mask - 1;

        for (rank, prob) in [(1u8, p2), (2u8, p4)] {
            let child = afterstate.with_spawn(pos, rank);
            let mut best = f32::NEG_INFINITY;
            let mut any = false;
            for dir in Direction::ALL {
                if let Some((next_after, reward)) = child.slide(dir) {
                    any = true;
                    let q = reward as f32 + model.evaluate(next_after);
                    if q > best {
                        best = q;
                    }
                }
            }
            if any {
                expected += prob * (best as f64);
            }
        }
    }
    expected as f32
}

fn collect_episode(
    model: &NTupleModel,
    seed: u64,
    start_board: Option<Board>,
    play_depth: u8,
    epsilon: f64,
    exact_backup_from: u32,
    capture_frontier: bool,
) -> EpisodeOutput {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut board = start_board.unwrap_or_else(|| Board::new(&mut rng));
    let mut traj = Vec::with_capacity(2048);
    let mut captures = Vec::with_capacity(16);
    let mut max_bucket_seen = FrontierBank::bucket_of(board);

    let mut searcher = if play_depth > 1 {
        Some(ExpectimaxSearcher::new(SearchConfig {
            depth: play_depth,
            min_prob: 0.0,
            cache_bits: 14, // 16k slots (~256 KB per worker, fast clear)
        }))
    } else {
        None
    };

    loop {
        let (after, reward, was_greedy) = if let Some(ref mut srch) = searcher {
            if let Some((_dir, after, reward, _q)) = srch.select_move(board, model) {
                (after, reward, true)
            } else {
                break;
            }
        } else {
            let mut legal = [(Board(0), 0u32, 0.0f32); 4];
            let mut count = 0usize;
            let mut best_idx = 0usize;
            let mut best_q = f32::NEG_INFINITY;

            for dir in Direction::ALL {
                if let Some((after, reward)) = board.slide(dir) {
                    let q = reward as f32 + model.evaluate(after);
                    legal[count] = (after, reward, q);
                    if q > best_q {
                        best_q = q;
                        best_idx = count;
                    }
                    count += 1;
                }
            }
            if count == 0 {
                break;
            }

            let (chosen_idx, was_greedy) = if epsilon > 0.0 && rng.gen_bool(epsilon) {
                let r = rng.gen_range(0..count);
                (r, r == best_idx)
            } else {
                (best_idx, true)
            };
            let (after, reward, _) = legal[chosen_idx];
            (after, reward, was_greedy)
        };

        let exact_target = if exact_backup_from > 0 && after.tile_sum() >= exact_backup_from {
            Some(exact_afterstate_target(model, after))
        } else {
            None
        };

        traj.push(StepRecord {
            afterstate: after,
            reward,
            was_greedy,
            exact_target,
        });

        board = after;
        board.spawn(&mut rng);

        if capture_frontier {
            let b = FrontierBank::bucket_of(board);
            if b > max_bucket_seen {
                captures.push((b, board));
                max_bucket_seen = b;
            }
        }
    }

    EpisodeOutput { traj, captures }
}

fn update_from_episode(model: &mut NTupleModel, traj: &[StepRecord], lambda: f32) {
    let n = traj.len();
    if n == 0 {
        return;
    }

    // Terminal afterstate has future return 0.0 (or exact expectation if enabled).
    let term_target = traj[n - 1].exact_target.unwrap_or(0.0);
    model.update(traj[n - 1].afterstate, term_target);
    let mut g_lambda = term_target;

    if lambda == 0.0 {
        for t in (0..n - 1).rev() {
            let target = if let Some(exact_y) = traj[t].exact_target {
                exact_y
            } else {
                let next = &traj[t + 1];
                next.reward as f32 + model.evaluate_board(next.afterstate)
            };
            model.update(traj[t].afterstate, target);
        }
    } else {
        for t in (0..n - 1).rev() {
            let target = if let Some(exact_y) = traj[t].exact_target {
                exact_y
            } else {
                let next = &traj[t + 1];
                let v_next = model.evaluate_board(next.afterstate);
                if next.was_greedy {
                    next.reward as f32 + (1.0 - lambda) * v_next + lambda * g_lambda
                } else {
                    next.reward as f32 + v_next
                }
            };
            model.update(traj[t].afterstate, target);
            g_lambda = target;
        }
    }
}

pub fn run_training(cfg: &TrainConfig) -> std::io::Result<(NTupleModel, EvalSummary)> {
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
            "games,moves,train_secs,moves_per_min,stages_active,ply,{}",
            EvalSummary::csv_header()
        )?;
    }

    let mut model = NTupleModel::new(
        cfg.layout,
        cfg.stages,
        cfg.optimizer,
        cfg.init_total,
        cfg.promote_after,
    );
    let mut frontier = FrontierBank::new();
    let mut master_rng = ChaCha12Rng::seed_from_u64(cfg.train_seed ^ 0xA5A5_5A5A_1234_5678);

    let eval_1ply_cfg = SearchConfig {
        depth: 1,
        min_prob: 0.0,
        cache_bits: 0,
    };
    let eval_3ply_cfg = SearchConfig {
        depth: 3,
        min_prob: 0.0,
        cache_bits: 18,
    };

    println!(
        "=== Training {:?} | {:?} | {:?} | lambda={} | frontier={:.2} (d={}) | exact_from={} ===",
        cfg.layout,
        cfg.stages,
        cfg.optimizer,
        cfg.lambda,
        cfg.frontier_frac,
        cfg.frontier_depth,
        cfg.exact_backup_from
    );

    let mut total_games: u64 = 0;
    let mut total_moves: u64 = 0;
    let mut train_secs: f64 = 0.0;
    let mut next_eval_games: u64 = if cfg.eval_every_games > 0 {
        cfg.eval_every_games
    } else {
        u64::MAX
    };
    let mut next_eval_secs: f64 = if cfg.eval_every_secs > 0.0 {
        cfg.eval_every_secs
    } else {
        f64::INFINITY
    };
    let mut best_mean: f64 = f64::NEG_INFINITY;
    let mut last_eval: Option<EvalSummary> = None;

    let log_eval = |model: &NTupleModel,
                    frontier: &FrontierBank,
                    games: u64,
                    moves: u64,
                    t_secs: f64,
                    best_mean: &mut f64|
     -> std::io::Result<EvalSummary> {
        let ev = evaluate_parallel(model, eval_1ply_cfg, cfg.eval_games, cfg.eval_seed);
        let mpm = if t_secs > 0.0 {
            (moves as f64 / t_secs) * 60.0
        } else {
            0.0
        };
        let label = format!("t={:3.0}s g={} ({:.0}M)", t_secs, games, moves as f64 / 1e6);
        ev.print_line(&label);

        let mut f = OpenOptions::new().append(true).open(&metrics_path)?;
        writeln!(
            f,
            "{},{},{:.3},{:.1},{},1,{}",
            games,
            moves,
            t_secs,
            mpm,
            model.max_promoted_stage() + 1,
            ev.to_csv_row(&label)
        )?;

        if cfg.eval_3ply_games > 0 {
            let ev3 = evaluate_parallel(
                model,
                eval_3ply_cfg,
                cfg.eval_3ply_games,
                cfg.eval_seed + 10_000_000,
            );
            let label3 = format!("  -> 3-ply ({:3.0}s)", t_secs);
            ev3.print_line(&label3);
            writeln!(
                f,
                "{},{},{:.3},{:.1},{},3,{}",
                games,
                moves,
                t_secs,
                mpm,
                model.max_promoted_stage() + 1,
                ev3.to_csv_row(&label3)
            )?;
        }

        if cfg.frontier_frac > 0.0 {
            println!("  frontier: {}", frontier.summary_string());
        }

        if cfg.save_checkpoints && ev.mean_score > *best_mean {
            *best_mean = ev.mean_score;
            model.save_weights(&cfg.out_dir.join("best.bin"))?;
        }
        Ok(ev)
    };

    let use_frontier = cfg.frontier_frac > 0.0;
    let num_frontier_target = ((cfg.batch_games as f64) * cfg.frontier_frac).round() as usize;

    loop {
        let batch_start = Instant::now();
        let base_ep_seed = cfg
            .train_seed
            .wrapping_mul(1_000_003)
            .wrapping_add(total_games);

        // Prepare episode starts: first (batch - frontier) are fresh games, rest are frontier restarts.
        let mut jobs: Vec<(u64, Option<Board>, u8)> = Vec::with_capacity(cfg.batch_games);
        for i in 0..cfg.batch_games {
            let ep_seed = base_ep_seed + i as u64;
            if use_frontier && i >= cfg.batch_games.saturating_sub(num_frontier_target) {
                if let Some((_bucket, start_b)) = frontier.sample(&mut master_rng) {
                    jobs.push((ep_seed, Some(start_b), cfg.frontier_depth.max(1)));
                    continue;
                }
            }
            jobs.push((ep_seed, None, 1));
        }

        // Parallel episode collection across all CPU cores (read-only shared model).
        let episodes: Vec<EpisodeOutput> = jobs
            .into_par_iter()
            .map(|(seed, start, depth)| {
                collect_episode(
                    &model,
                    seed,
                    start,
                    depth,
                    cfg.epsilon,
                    cfg.exact_backup_from,
                    use_frontier,
                )
            })
            .collect();

        // Update frontier bank and apply sequential backward TD updates.
        let mut batch_moves = 0u64;
        for ep in &episodes {
            if use_frontier {
                for &(bucket, board) in &ep.captures {
                    frontier.push(bucket, board);
                }
            }
            batch_moves += ep.traj.len() as u64;
            update_from_episode(&mut model, &ep.traj, cfg.lambda);
        }

        train_secs += batch_start.elapsed().as_secs_f64();
        total_games += cfg.batch_games as u64;
        total_moves += batch_moves;

        let done_games = cfg.max_games > 0 && total_games >= cfg.max_games;
        let done_time = cfg.max_secs > 0.0 && train_secs >= cfg.max_secs;
        let due_games = total_games >= next_eval_games;
        let due_secs = train_secs >= next_eval_secs;

        if due_games || due_secs || done_games || done_time {
            last_eval = Some(log_eval(
                &model,
                &frontier,
                total_games,
                total_moves,
                train_secs,
                &mut best_mean,
            )?);
            if cfg.eval_every_games > 0 {
                while next_eval_games <= total_games {
                    next_eval_games += cfg.eval_every_games;
                }
            }
            if cfg.eval_every_secs > 0.0 {
                while next_eval_secs <= train_secs {
                    next_eval_secs += cfg.eval_every_secs;
                }
            }
        }

        if done_games || done_time {
            break;
        }
    }

    let mpm = if train_secs > 0.0 {
        (total_moves as f64 / train_secs) * 60.0
    } else {
        0.0
    };
    println!(
        "Finished: {} games, {:.2}M moves in {:.2}s ({:.1}M moves/min), stage updates: {:?}",
        total_games,
        total_moves as f64 / 1e6,
        train_secs,
        mpm / 1e6,
        model.stage_updates()
    );

    if cfg.save_checkpoints {
        model.save_weights(&cfg.out_dir.join("latest.bin"))?;
    }

    if cfg.final_3ply_games > 0 {
        let ev3 = evaluate_parallel(
            &model,
            eval_3ply_cfg,
            cfg.final_3ply_games,
            cfg.eval_seed + 10_000_000,
        );
        ev3.print_line("FINAL 3-ply exact");
    }

    Ok((model, last_eval.unwrap()))
}
