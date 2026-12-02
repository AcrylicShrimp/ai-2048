mod engine;
mod eval;
mod gridnet;
mod gridtrain;
mod ntuple;
mod relnet;
mod reltrain;
mod search;
mod train;

use clap::{Parser, Subcommand, ValueEnum};
use gridnet::GridNetConfig;
use gridtrain::GridTdConfig;
use ntuple::{LayoutKind, NTupleModel, OptimizerKind, StageScheme};
use relnet::RelNetConfig;
use reltrain::{RelExitConfig, RelRlConfig, RelTdConfig};
use search::SearchConfig;
use std::path::PathBuf;
use std::time::Instant;
use train::{TrainConfig, run_training};

#[derive(Parser)]
#[command(name = "ai-2048", about = "Fast pure-Rust 2048 AI research lab")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum LayoutArg {
    Yeh4,
    Matsuzaki8,
}

impl From<LayoutArg> for LayoutKind {
    fn from(v: LayoutArg) -> Self {
        match v {
            LayoutArg::Yeh4 => LayoutKind::Yeh4,
            LayoutArg::Matsuzaki8 => LayoutKind::Matsuzaki8,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum OptArg {
    Fixed,
    Tc,
    DecayedTc,
}

#[derive(Subcommand)]
enum Command {
    /// Train an N-tuple model with periodic held-out evaluation.
    Train {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value = "yeh4")]
        layout: LayoutArg,
        #[arg(long, value_enum, default_value = "tc")]
        opt: OptArg,
        /// Learning rate (for fixed) or base beta (for tc / decayed-tc).
        #[arg(long, default_value_t = 0.5)]
        lr: f32,
        /// Exponential decay factor for decayed-tc (ignored by fixed/tc).
        #[arg(long, default_value_t = 0.995)]
        tc_decay: f32,
        /// Number of tile-sum stages (1 = single stage).
        #[arg(long, default_value_t = 1)]
        stages: usize,
        /// Tile-sum step per stage when stages > 1.
        #[arg(long, default_value_t = 4096)]
        stage_step: u32,
        /// Minimum visits in stage s before promoting weights from s - 1.
        #[arg(long, default_value_t = 1_000_000)]
        promote_after: u64,
        /// Initial total afterstate value (optimistic init if > 0).
        #[arg(long, default_value_t = 0.0)]
        init_val: f32,
        /// TD(lambda) parameter in [0.0, 1.0].
        #[arg(long, default_value_t = 0.0)]
        lambda: f32,
        /// Epsilon-greedy exploration probability.
        #[arg(long, default_value_t = 0.0)]
        epsilon: f64,
        /// Fraction of each batch restarted from Frontier Bank (0.0 = disabled).
        #[arg(long, default_value_t = 0.0)]
        frontier_frac: f64,
        /// Search depth during Frontier Restart episodes (1 or 2).
        #[arg(long, default_value_t = 1)]
        frontier_depth: u8,
        /// Minimum tile sum to use Exact 1-step Bellman Expectation backup (0 = disabled).
        #[arg(long, default_value_t = 0)]
        exact_backup_from: u32,
        /// Parallel games collected per update batch.
        #[arg(long, default_value_t = 64)]
        batch_games: usize,
        /// Maximum training episodes (0 = unlimited).
        #[arg(long, default_value_t = 0)]
        max_games: u64,
        /// Maximum training wall seconds excluding eval/IO (0 = unlimited).
        #[arg(long, default_value_t = 30.0)]
        max_secs: f64,
        /// Evaluate every N games (0 = disable game-based eval cadence).
        #[arg(long, default_value_t = 0)]
        eval_every: u64,
        /// Evaluate every S training seconds (0 = disable time-based eval cadence).
        #[arg(long, default_value_t = 30.0)]
        eval_every_secs: f64,
        /// Number of held-out games per periodic 1-ply eval.
        #[arg(long, default_value_t = 256)]
        eval_games: usize,
        /// Number of held-out games per periodic exact 3-ply eval (0 = disabled).
        #[arg(long, default_value_t = 0)]
        eval_3ply: usize,
        /// Number of held-out games for final exact 3-ply eval (0 = skip).
        #[arg(long, default_value_t = 64)]
        final_3ply: usize,
        /// Training RNG seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Held-out evaluation base seed.
        #[arg(long, default_value_t = 100_000_000)]
        eval_seed: u64,
        /// Skip writing checkpoint files.
        #[arg(long, default_value_t = false)]
        no_save: bool,
    },
    /// Evaluate a saved checkpoint with Expectimax search.
    Eval {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value_t = 1)]
        depth: u8,
        #[arg(long, default_value_t = 0.0)]
        min_prob: f64,
        #[arg(long, default_value_t = 18)]
        cache_bits: u8,
        #[arg(long, default_value_t = 256)]
        games: usize,
        #[arg(long, default_value_t = 100_000_000)]
        seed: u64,
    },
    /// Quick engine throughput benchmark (random play slides/sec).
    BenchEngine {
        #[arg(long, default_value_t = 10_000)]
        games: usize,
    },
    /// Zero-shot scale generalization test: train RelNet-Inv vs RelNet-Abs ONLY on <= max_tile,
    /// then evaluate full unconstrained games beyond that tile!
    RelZeroshot {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long, default_value_t = 48)]
        d_model: usize,
        #[arg(long, default_value_t = 3)]
        layers: usize,
        #[arg(long, default_value_t = 4096)]
        max_train_tile: u32,
        #[arg(long, default_value_t = 120_000)]
        samples: usize,
        #[arg(long, default_value_t = 1200)]
        steps: usize,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        #[arg(long, default_value_t = 2e-3)]
        lr: f32,
        #[arg(long, default_value_t = false)]
        scalar_only: bool,
        #[arg(long, default_value_t = false)]
        inv_only: bool,
        #[arg(long)]
        save: Option<PathBuf>,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// Pure from-scratch RelNet v2 RL (Frontier Restart + Parent Replay + Sibling Multi-Spawn Expectimax + EMA Target Net).
    RelTrain {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 48)]
        d_model: usize,
        #[arg(long, default_value_t = 3)]
        layers: usize,
        #[arg(long, default_value_t = false)]
        abs_mode: bool,
        #[arg(long, default_value_t = true)]
        scalar_only: bool,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 0.995)]
        gamma: f32,
        #[arg(long, default_value_t = 0.85)]
        lambda: f32,
        #[arg(long, default_value_t = 0.7)]
        anchor_weight: f32,
        #[arg(long, default_value_t = 0.005)]
        ema_tau: f32,
        #[arg(long, default_value_t = 0.02)]
        epsilon: f64,
        #[arg(long, default_value_t = 0.5)]
        frontier_frac: f64,
        #[arg(long, default_value_t = 80_000)]
        replay_cap: usize,
        #[arg(long, default_value_t = 256)]
        num_envs: usize,
        #[arg(long, default_value_t = 48)]
        parents_per_batch: usize,
        #[arg(long, default_value_t = 2)]
        target_spawns: usize,
        #[arg(long, default_value_t = 2)]
        updates_per_step: usize,
        #[arg(long, default_value_t = 300.0)]
        max_secs: f64,
        #[arg(long, default_value_t = 60.0)]
        eval_every_secs: f64,
        #[arg(long, default_value_t = 128)]
        eval_games: usize,
        #[arg(long, default_value_t = 16)]
        eval_2ply: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// Pure from-scratch RelNet v2 Exact 2-Ply Expectimax Expert Iteration (zero teacher, zero spawn noise).
    RelExit {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value_t = 48)]
        d_model: usize,
        #[arg(long, default_value_t = 3)]
        layers: usize,
        #[arg(long, default_value_t = false)]
        abs_mode: bool,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 2e-4)]
        lr_min: f32,
        #[arg(long, default_value_t = 0.995)]
        gamma: f32,
        #[arg(long, default_value_t = 0.96)]
        lambda: f32,
        #[arg(long, default_value_t = 0.5)]
        anchor_weight: f32,
        #[arg(long, default_value_t = 0.25)]
        ema_tau: f32,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        double_q: bool,
        #[arg(long, default_value_t = 0.02)]
        epsilon: f64,
        #[arg(long, default_value_t = 0.30)]
        frontier_frac: f64,
        #[arg(long, default_value_t = 32)]
        games_per_iter: usize,
        #[arg(long, default_value_t = 40_000)]
        replay_cap: usize,
        #[arg(long, default_value_t = 64)]
        parents_per_batch: usize,
        #[arg(long, default_value_t = 2.0)]
        replay_ratio: f64,
        #[arg(long, default_value_t = 300.0)]
        max_secs: f64,
        #[arg(long, default_value_t = 60.0)]
        eval_every_secs: f64,
        #[arg(long, default_value_t = 128)]
        eval_games: usize,
        #[arg(long, default_value_t = 16)]
        eval_2ply: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// High-throughput 12-core Fresh Double-Q n-step Afterstate TD + Frontier Restart (zero stale targets).
    RelTd {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value_t = 48)]
        d_model: usize,
        #[arg(long, default_value_t = 3)]
        layers: usize,
        #[arg(long, default_value_t = false)]
        abs_mode: bool,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 1e-4)]
        lr_min: f32,
        #[arg(long, default_value_t = 1.0)]
        gamma: f32,
        #[arg(long, default_value_t = 4)]
        n_step: usize,
        #[arg(long, default_value_t = 0.005)]
        ema_tau: f32,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        clip_double_q: bool,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        exact_target: bool,
        #[arg(long, default_value_t = 0.0)]
        epsilon: f64,
        #[arg(long, default_value_t = 0.45)]
        frontier_frac: f64,
        #[arg(long, default_value_t = 0)]
        scout_games: usize,
        #[arg(long, default_value_t = 120.0)]
        scout_every_secs: f64,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        sib_distill: bool,
        #[arg(long, default_value_t = 256)]
        num_envs: usize,
        #[arg(long, default_value_t = 200_000)]
        replay_cap: usize,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        #[arg(long, default_value_t = 1)]
        updates_per_step: usize,
        #[arg(long, default_value_t = 300.0)]
        max_secs: f64,
        #[arg(long, default_value_t = 60.0)]
        eval_every_secs: f64,
        #[arg(long, default_value_t = 64)]
        eval_games: usize,
        #[arg(long, default_value_t = 16)]
        eval_2ply: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// Evaluate a saved RelNet checkpoint at 1-ply, 2-ply, and/or 3-ply.
    RelEval {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value_t = 128)]
        games_1ply: usize,
        #[arg(long, default_value_t = 32)]
        games_2ply: usize,
        #[arg(long, default_value_t = 0)]
        games_3ply: usize,
        #[arg(long, default_value_t = 0.005)]
        min_prob: f64,
        #[arg(long, default_value_t = 0)]
        games_4ply: usize,
        #[arg(long, default_value_t = 0.006)]
        min_prob_4ply: f64,
        #[arg(long, default_value_t = 500_000_000)]
        seed: u64,
    },
    /// Capacity diagnostic probe for GridNet (pure-SGEMM D4-canonical 2D Conv ResNet).
    GridProbe {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long, default_value_t = 96)]
        channels: usize,
        #[arg(long, default_value_t = 4)]
        blocks: usize,
        #[arg(long, default_value_t = 300_000)]
        samples: usize,
        #[arg(long, default_value_t = 3000)]
        steps: usize,
        #[arg(long, default_value_t = 192)]
        batch_size: usize,
        #[arg(long, default_value_t = 1.5e-3)]
        lr: f32,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// Pure from-scratch GridNet 12-core Fresh Double-Q n-step Afterstate TD + Frontier + 2-Ply Scouts.
    GridTd {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value_t = 96)]
        channels: usize,
        #[arg(long, default_value_t = 4)]
        blocks: usize,
        #[arg(long, default_value_t = 1e-3)]
        lr: f32,
        #[arg(long, default_value_t = 1e-4)]
        lr_min: f32,
        #[arg(long, default_value_t = 1.0)]
        gamma: f32,
        #[arg(long, default_value_t = 4)]
        n_step: usize,
        #[arg(long, default_value_t = 0.005)]
        ema_tau: f32,
        #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
        clip_double_q: bool,
        #[arg(long, default_value_t = 0.0)]
        epsilon: f64,
        #[arg(long, default_value_t = 0.55)]
        frontier_frac: f64,
        #[arg(long, default_value_t = 16)]
        scout_games: usize,
        #[arg(long, default_value_t = 150.0)]
        scout_every_secs: f64,
        #[arg(long, default_value_t = 256)]
        num_envs: usize,
        #[arg(long, default_value_t = 300_000)]
        replay_cap: usize,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        #[arg(long, default_value_t = 1)]
        updates_per_step: usize,
        #[arg(long, default_value_t = 600.0)]
        max_secs: f64,
        #[arg(long, default_value_t = 120.0)]
        eval_every_secs: f64,
        #[arg(long, default_value_t = 64)]
        eval_games: usize,
        #[arg(long, default_value_t = 16)]
        eval_2ply: usize,
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },
    /// Evaluate a saved GridNet checkpoint at 1-ply, 2-ply, and/or 3-ply.
    GridEval {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value_t = 64)]
        games_1ply: usize,
        #[arg(long, default_value_t = 16)]
        games_2ply: usize,
        #[arg(long, default_value_t = 16)]
        games_3ply: usize,
        #[arg(long, default_value_t = 0.005)]
        min_prob: f64,
        #[arg(long, default_value_t = 500_000_000)]
        seed: u64,
    },
}

fn main() -> std::io::Result<()> {
    engine::init_tables();
    let cli = Cli::parse();

    match cli.cmd {
        Command::Train {
            out,
            layout,
            opt,
            lr,
            tc_decay,
            stages,
            stage_step,
            promote_after,
            init_val,
            lambda,
            epsilon,
            frontier_frac,
            frontier_depth,
            exact_backup_from,
            batch_games,
            max_games,
            max_secs,
            eval_every,
            eval_every_secs,
            eval_games,
            eval_3ply,
            final_3ply,
            seed,
            eval_seed,
            no_save,
        } => {
            let optimizer = match opt {
                OptArg::Fixed => OptimizerKind::Fixed { lr },
                OptArg::Tc => OptimizerKind::Tc { beta: lr },
                OptArg::DecayedTc => OptimizerKind::DecayedTc {
                    beta: lr,
                    decay: tc_decay,
                },
            };
            let stage_scheme = if stages <= 1 {
                StageScheme::Single
            } else {
                StageScheme::SumStep {
                    step: stage_step,
                    count: stages,
                }
            };
            let cfg = TrainConfig {
                out_dir: out,
                layout: layout.into(),
                stages: stage_scheme,
                optimizer,
                init_total: init_val,
                promote_after,
                lambda,
                epsilon,
                frontier_frac,
                frontier_depth,
                exact_backup_from,
                batch_games,
                max_games,
                max_secs,
                eval_every_games: eval_every,
                eval_every_secs,
                eval_games,
                eval_3ply_games: eval_3ply,
                eval_seed,
                train_seed: seed,
                final_3ply_games: final_3ply,
                save_checkpoints: !no_save,
            };
            let _ = run_training(&cfg)?;
        }
        Command::Eval {
            weights,
            depth,
            min_prob,
            cache_bits,
            games,
            seed,
        } => {
            let t0 = Instant::now();
            let model = NTupleModel::load_weights(&weights, false)?;
            println!(
                "Loaded {:?} ({:?}, {} active stages) in {:.2}s",
                model.layout,
                model.stages_scheme,
                model.max_promoted_stage() + 1,
                t0.elapsed().as_secs_f64()
            );
            let cfg = SearchConfig {
                depth,
                min_prob,
                cache_bits,
            };
            let summary = eval::evaluate_parallel(&model, cfg, games, seed);
            summary.print_line(&format!("d={} p={:.0e}", depth, min_prob));
        }
        Command::BenchEngine { games } => {
            use rand::SeedableRng;
            use rand_chacha::ChaCha12Rng;
            use rayon::prelude::*;

            let t0 = Instant::now();
            let total_moves: u64 = (0..games)
                .into_par_iter()
                .map(|i| {
                    let mut rng = ChaCha12Rng::seed_from_u64(i as u64);
                    let mut b = engine::Board::new(&mut rng);
                    let mut mv = 0u64;
                    'game: loop {
                        for dir in engine::Direction::ALL {
                            if let Some((after, _)) = b.slide(dir) {
                                b = after;
                                b.spawn(&mut rng);
                                mv += 1;
                                continue 'game;
                            }
                        }
                        break;
                    }
                    mv
                })
                .sum();
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "Engine bench: {} games, {} moves in {:.3}s ({:.1}M moves/sec)",
                games,
                total_moves,
                secs,
                (total_moves as f64 / secs) / 1e6
            );
        }
        Command::RelZeroshot {
            teacher,
            d_model,
            layers,
            max_train_tile,
            samples,
            steps,
            batch_size,
            lr,
            scalar_only,
            inv_only,
            save,
            seed,
        } => {
            reltrain::run_zeroshot_test(
                &teacher,
                d_model,
                layers,
                max_train_tile,
                samples,
                steps,
                batch_size,
                lr,
                scalar_only,
                inv_only,
                save.as_deref(),
                seed,
            )?;
        }
        Command::RelTrain {
            out,
            d_model,
            layers,
            abs_mode,
            scalar_only,
            lr,
            gamma,
            lambda,
            anchor_weight,
            ema_tau,
            epsilon,
            frontier_frac,
            replay_cap,
            num_envs,
            parents_per_batch,
            target_spawns,
            updates_per_step,
            max_secs,
            eval_every_secs,
            eval_games,
            eval_2ply,
            seed,
        } => {
            let cfg = RelRlConfig {
                out_dir: out,
                net_cfg: RelNetConfig {
                    d_model,
                    n_heads: 4,
                    n_layers: layers,
                    abs_mode,
                    scalar_only,
                },
                lr,
                weight_decay: 1e-4,
                gamma,
                lambda,
                anchor_weight,
                ema_tau,
                epsilon,
                frontier_frac,
                replay_cap,
                num_envs,
                parents_per_batch,
                target_spawns,
                updates_per_step,
                max_secs,
                eval_every_secs,
                eval_games,
                eval_2ply_games: eval_2ply,
                seed,
            };
            let _ = reltrain::run_relnet_rl(&cfg)?;
        }
        Command::RelExit {
            out,
            resume,
            d_model,
            layers,
            abs_mode,
            lr,
            lr_min,
            gamma,
            lambda,
            anchor_weight,
            ema_tau,
            double_q,
            epsilon,
            frontier_frac,
            games_per_iter,
            replay_cap,
            parents_per_batch,
            replay_ratio,
            max_secs,
            eval_every_secs,
            eval_games,
            eval_2ply,
            seed,
        } => {
            let cfg = RelExitConfig {
                out_dir: out,
                resume,
                net_cfg: RelNetConfig {
                    d_model,
                    n_heads: 4,
                    n_layers: layers,
                    abs_mode,
                    scalar_only: true,
                },
                lr,
                lr_min,
                weight_decay: 1e-4,
                gamma,
                lambda,
                anchor_weight,
                ema_tau,
                double_q,
                epsilon,
                frontier_frac,
                games_per_iter,
                replay_cap,
                parents_per_batch,
                replay_ratio,
                max_secs,
                eval_every_secs,
                eval_games,
                eval_2ply_games: eval_2ply,
                seed,
            };
            let _ = reltrain::run_relnet_exit(&cfg)?;
        }
        Command::RelTd {
            out,
            resume,
            d_model,
            layers,
            abs_mode,
            lr,
            lr_min,
            gamma,
            n_step,
            ema_tau,
            clip_double_q,
            exact_target,
            epsilon,
            frontier_frac,
            scout_games,
            scout_every_secs,
            sib_distill,
            num_envs,
            replay_cap,
            batch_size,
            updates_per_step,
            max_secs,
            eval_every_secs,
            eval_games,
            eval_2ply,
            seed,
        } => {
            let cfg = RelTdConfig {
                out_dir: out,
                resume,
                net_cfg: RelNetConfig {
                    d_model,
                    n_heads: 4,
                    n_layers: layers,
                    abs_mode,
                    scalar_only: true,
                },
                lr,
                lr_min,
                weight_decay: 1e-4,
                gamma,
                n_step,
                ema_tau,
                clip_double_q,
                exact_target,
                epsilon,
                frontier_frac,
                scout_games,
                scout_every_secs,
                sib_distill,
                num_envs,
                replay_cap,
                batch_size,
                updates_per_step,
                max_secs,
                eval_every_secs,
                eval_games,
                eval_2ply_games: eval_2ply,
                seed,
            };
            let _ = reltrain::run_relnet_td(&cfg)?;
        }
        Command::RelEval {
            weights,
            games_1ply,
            games_2ply,
            games_3ply,
            min_prob,
            games_4ply,
            min_prob_4ply,
            seed,
        } => {
            let model = relnet::RelNet::load(&weights)?;
            println!(
                "Loaded RelNet ({} params, d={}, L={}, abs={})",
                model.param_count(),
                model.cfg.d_model,
                model.cfg.n_layers,
                model.cfg.abs_mode
            );
            if games_1ply > 0 {
                let ev1 = reltrain::eval_relnet_1ply(&model, games_1ply, seed);
                ev1.print_line("1-ply");
            }
            if games_2ply > 0 {
                let ev2 = reltrain::eval_relnet_2ply(&model, games_2ply, seed + 10_000_000);
                ev2.print_line("2-ply");
            }
            if games_3ply > 0 {
                let ev3 =
                    reltrain::eval_relnet_3ply(&model, games_3ply, min_prob, seed + 20_000_000);
                ev3.print_line(&format!("3-ply p={:.0e}", min_prob));
            }
            if games_4ply > 0 {
                let ev4 = reltrain::eval_relnet_4ply(
                    &model,
                    games_4ply,
                    min_prob_4ply,
                    seed + 30_000_000,
                );
                ev4.print_line(&format!("4-ply p={:.0e}", min_prob_4ply));
            }
        }
        Command::GridProbe {
            teacher,
            channels,
            blocks,
            samples,
            steps,
            batch_size,
            lr,
            seed,
        } => {
            let cfg = GridNetConfig {
                channels,
                n_blocks: blocks,
                head_ch: 32,
                head_hidden: 256,
            };
            gridtrain::run_grid_probe(&teacher, cfg, samples, steps, batch_size, lr, seed)?;
        }
        Command::GridTd {
            out,
            resume,
            channels,
            blocks,
            lr,
            lr_min,
            gamma,
            n_step,
            ema_tau,
            clip_double_q,
            epsilon,
            frontier_frac,
            scout_games,
            scout_every_secs,
            num_envs,
            replay_cap,
            batch_size,
            updates_per_step,
            max_secs,
            eval_every_secs,
            eval_games,
            eval_2ply,
            seed,
        } => {
            let cfg = GridTdConfig {
                out_dir: out,
                resume,
                net_cfg: GridNetConfig {
                    channels,
                    n_blocks: blocks,
                    head_ch: 32,
                    head_hidden: 256,
                },
                lr,
                lr_min,
                weight_decay: 1e-4,
                gamma,
                n_step,
                ema_tau,
                clip_double_q,
                epsilon,
                frontier_frac,
                scout_games,
                scout_every_secs,
                num_envs,
                replay_cap,
                batch_size,
                updates_per_step,
                max_secs,
                eval_every_secs,
                eval_games,
                eval_2ply_games: eval_2ply,
                seed,
            };
            let _ = gridtrain::run_grid_td(&cfg)?;
        }
        Command::GridEval {
            weights,
            games_1ply,
            games_2ply,
            games_3ply,
            min_prob,
            seed,
        } => {
            let model = gridnet::GridNet::load(&weights)?;
            println!(
                "Loaded GridNet ({} params, C={}, L={})",
                model.param_count(),
                model.cfg.channels,
                model.cfg.n_blocks
            );
            if games_1ply > 0 {
                let ev1 = gridtrain::eval_grid_1ply(&model, games_1ply, seed);
                ev1.print_line("1-ply");
            }
            if games_2ply > 0 {
                let ev2 = gridtrain::eval_grid_2ply(&model, games_2ply, seed + 10_000_000);
                ev2.print_line("2-ply");
            }
            if games_3ply > 0 {
                let ev3 =
                    gridtrain::eval_grid_3ply(&model, games_3ply, min_prob, seed + 20_000_000);
                ev3.print_line(&format!("3-ply p={:.0e}", min_prob));
            }
        }
    }
    Ok(())
}
