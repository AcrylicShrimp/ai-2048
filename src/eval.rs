//! Reproducible parallel evaluation harness for standard 2048 agents.

use crate::engine::Board;
use crate::search::{AfterstateEvaluator, ExpectimaxSearcher, SearchConfig};
use rand::SeedableRng;
use rand_chacha::ChaCha12Rng;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub struct GameResult {
    pub seed: u64,
    pub score: u32,
    pub moves: u32,
    pub max_tile: u32,
    pub eval_calls: u64,
}

#[derive(Clone, Debug)]
pub struct EvalSummary {
    pub games: usize,
    pub mean_score: f64,
    pub median_score: f64,
    pub max_score: u32,
    pub mean_moves: f64,
    pub reach_2048: f64,
    pub reach_4096: f64,
    pub reach_8192: f64,
    pub reach_16384: f64,
    pub reach_32768: f64,
    pub wall_secs: f64,
    pub ms_per_move_amortized: f64,
    pub evals_per_move: f64,
}

impl EvalSummary {
    pub fn print_line(&self, label: &str) {
        println!(
            "{label:<22} | mean {:8.0} | med {:8.0} | max {:6} | 2k {:5.1}% | 4k {:5.1}% | 8k {:5.1}% | 16k {:5.1}% | 32k {:4.1}% | {:.2}s ({:.3} ms/mv)",
            self.mean_score,
            self.median_score,
            self.max_score,
            self.reach_2048 * 100.0,
            self.reach_4096 * 100.0,
            self.reach_8192 * 100.0,
            self.reach_16384 * 100.0,
            self.reach_32768 * 100.0,
            self.wall_secs,
            self.ms_per_move_amortized,
        );
    }

    pub fn csv_header() -> &'static str {
        "label,games,mean_score,median_score,max_score,mean_moves,reach_2048,reach_4096,reach_8192,reach_16384,reach_32768,wall_secs,ms_per_move,evals_per_move"
    }

    pub fn to_csv_row(&self, label: &str) -> String {
        format!(
            "{label},{},{:.2},{:.2},{},{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6},{:.2}",
            self.games,
            self.mean_score,
            self.median_score,
            self.max_score,
            self.mean_moves,
            self.reach_2048,
            self.reach_4096,
            self.reach_8192,
            self.reach_16384,
            self.reach_32768,
            self.wall_secs,
            self.ms_per_move_amortized,
            self.evals_per_move,
        )
    }
}

pub fn play_game<E: AfterstateEvaluator + ?Sized>(
    eval: &E,
    searcher: &mut ExpectimaxSearcher,
    seed: u64,
) -> GameResult {
    searcher.clear_cache();
    searcher.eval_calls = 0;
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut board = Board::new(&mut rng);
    let mut score = 0u32;
    let mut moves = 0u32;

    while let Some((_dir, after, reward, _q)) = searcher.select_move(board, eval) {
        score += reward;
        moves += 1;
        board = after;
        board.spawn(&mut rng);
    }

    GameResult {
        seed,
        score,
        moves,
        max_tile: board.max_tile(),
        eval_calls: searcher.eval_calls,
    }
}

pub fn evaluate_parallel<E: AfterstateEvaluator + ?Sized>(
    eval: &E,
    search_cfg: SearchConfig,
    num_games: usize,
    base_seed: u64,
) -> EvalSummary {
    let t0 = Instant::now();
    let results: Vec<GameResult> = (0..num_games)
        .into_par_iter()
        .map_init(
            || ExpectimaxSearcher::new(search_cfg),
            |searcher, i| play_game(eval, searcher, base_seed + i as u64),
        )
        .collect();
    let wall_secs = t0.elapsed().as_secs_f64();

    let n = results.len() as f64;
    let mut scores: Vec<u32> = results.iter().map(|r| r.score).collect();
    scores.sort_unstable();
    let median_score = if scores.is_empty() {
        0.0
    } else if scores.len() % 2 == 1 {
        scores[scores.len() / 2] as f64
    } else {
        (scores[scores.len() / 2 - 1] as f64 + scores[scores.len() / 2] as f64) * 0.5
    };
    let max_score = scores.last().copied().unwrap_or(0);
    let total_score: u64 = results.iter().map(|r| r.score as u64).sum();
    let total_moves: u64 = results.iter().map(|r| r.moves as u64).sum();
    let total_evals: u64 = results.iter().map(|r| r.eval_calls).sum();

    let frac = |tile: u32| -> f64 {
        results.iter().filter(|r| r.max_tile >= tile).count() as f64 / n
    };

    EvalSummary {
        games: results.len(),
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
