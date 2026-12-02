# AGENTS.md — Research & Engineering Guide for Pure-DL + RL 2048

This guide defines the scientific workflow, verification discipline, systems rules, and GPU operational hygiene for this repository.

> **Living Experiment Memory**: Specific model recipes, hyperparameters, benchmark tables, and past wins/failures live in [EXPERIMENTS.md](EXPERIMENTS.md) — **not** here. Recipes are expected to evolve. Always read `EXPERIMENTS.md` before designing a new experiment so you build on prior evidence rather than repeating already-diagnosed failures, and update `EXPERIMENTS.md` after every completed run.

---

## 1. Mission & Non-Negotiable Constraints

1. **100% Pure Deep Learning + RL from Random Initialization**:
   - Standard 2048 rules (`2` spawns with `p = 0.9`, `4` spawns with `p = 0.1`, uniform over empty cells).
   - **Strictly forbidden**: N-tuple lookup tables, external teachers / distillation from classical solvers, or 2048-specific hand-crafted reward/evaluation heuristics (no snake bonuses, corner rewards, monotonicity scores, merge shaping, or hand-tuned survival terms).
   - **Allowed**: General neural architectures (Transformers, DeepSets, D4 equivariance, scale-invariant/relative representations, hybrid/distributional heads), general RL algorithms, and exact standard-rules game-tree search (1–4 ply Expectimax).
2. **Apples-to-Apples Scientific Control**:
   - When iterating on the RL recipe or training dynamics, keep model capacity fixed against the current reference baseline (see `EXPERIMENTS.md`) so gains are cleanly attributable to the recipe rather than parameter scaling.
   - Evaluate candidate checkpoints on the **same unseen deterministic 64-game held-out benchmark** for clean A/B comparison:
     ```bash
     RAYON_NUM_THREADS=12 python -u train_gpu.py \
       --eval-only <ckpt.pt> --bf16 --compile --chunk-size 8192 \
       --eval-seed 777000000 --eval-1ply 64 --eval-2ply 64 --eval-3ply 64 --eval-4ply 64 \
       --min-prob 0.005 --min-prob-4ply 0.008
     ```
3. **Read-Only External Archives**: If `ai-2048-research/` exists locally, never modify it and keep it gitignored.

---

## 2. Research Methodology: Bottleneck-First Causal Debugging

Do not tune hyperparameters blindly or jump straight to scaling model size when performance plateaus.

1. **Read Prior Evidence First (`EXPERIMENTS.md`)**:
   - Review what has already worked well (e.g., scale-invariant relative representations, exact Expectimax TD, stratified replay, Polyak EMA) and what previously failed — along with the **exact root cause** of each failure.
   - Treat past failures as revisitable *only* when you explicitly address their diagnosed root cause (for example, revisiting distributional heads or multi-step targets with a concrete fix for the previously measured bias/resolution/throughput bottleneck).
2. **Run a 10-Second Causal Probe Before Changing Code**:
   - **When play quality stalls at a tile boundary** (`4k`, `8k`, `16k`, `32k`), inspect the model's **actual predicted values `V(s)`** on targeted diagnostic boards:
     - Almost-dead / 1-empty / dead checkerboards (tests terminal death sensing).
     - Identical board geometry scaled across `r_max = 9..15` (`512..32768`) (tests scale invariance & OOD cliffs).
     - Pre-merge vs post-merge pairs (`8192+8192 → 16384`, `16384+16384 → 32768`) (tests merge hesitation).
   - **When throughput (`upd/s` or GPU util) lags**, run a 40-step per-line millisecond micro-profiler (`sample`, `expand`, `extract`, `gpu_m`, `select`, `gpu_t`, `reduce`, `bwd`, `ema`, etc.) instead of guessing.
3. **Check Quantitative Sanity Laws Before Launching GPU Runs**:
   - **Bellman Propagation Depth (`gamma = 1.0`)**:
     $$\Delta V \approx (U \cdot \tau) \cdot r_{\text{step}}, \qquad r_{\text{step}} \approx 25\text{–}34\text{ pts}$$
     Estimate expected updates `U = upd/s × max_secs` and total Bellman sweeps `U × tau_avg` beforehand so you don't accidentally throttle value propagation (e.g., via overly large batch size or slow target updates).
   - **Zero-Drift Check for Value Transforms & Pruned Trees**:
     Under `gamma = 1.0`, even a small per-step bias (`±50 pts`) compounds to `±50,000+ pts` over `1,000` sweeps. Whenever introducing nonlinear value transforms (e.g., sqrt/log bins) or pruned Expectimax trees, verify numerical unbiasedness (`E[v(z)] - y ≈ 0`, no dropped probability mass on pruned branches) with a quick script before training.
4. **Mandatory Pre-Flight Verification**:
   - After any Rust change: `cd gpu/fast2048 && cargo build --release` (zero warnings).
   - After any model/loss change: run `--self-test` verifying **strict IEEE FP32 D4 8-symmetry invariance (`rel < 1e-4`, TF32 disabled during the check)** and finite non-zero backward gradients.
   - Before any long GPU run (25–50m): run a **45–55s live smoke test** (`--max-secs 50 --scout-games 0`) to confirm zero CUDA Graph / aliasing issues, clean initial `V`, clean `loss`, and realistic `upd/s`.
5. **Fail Fast & Log Everything**:
   - If a live run clearly exhibits a structural pathology (runaway `loss` / `V` overestimation spiral, severe throughput bottleneck, or broken resume), stop early, diagnose why, log the outcome and root cause in `EXPERIMENTS.md`, and pivot.

---

## 3. Core Engineering & Systems Discipline (`gpu/`)

- **Preserve Exact Symmetries & Unbiased Search**:
  - Maintain strict D4 8-symmetry equivariance/invariance in the network and D4-canonical board deduplication in Rust.
  - Never drop probability mass when pruning low-probability spawns in Expectimax; accumulate pruned mass onto a clean fallback estimate.
- **Avoid Known PyTorch / CUDA Traps**:
  - **Pinned `uint8` DMA → GPU `int32`**: Avoid `.to(device, dtype=torch.long)` on pinned `uint8` tensors (it casts on CPU first and breaks async DMA). Transfer `uint8` asynchronously and cast to `int32` on GPU.
  - **CUDA Graphs (`mode="reduce-overhead"`)**: Use fixed bucket shapes + `torch.compiler.cudagraph_mark_step_begin()` to eliminate CPU kernel-launch bottlenecks and allocator fragmentation on cloud hosts.
  - **No `.eval()` / `.train()` Toggling in Compiled Loops**: Avoid invalidating Dynamo guards when the model has no Dropout/BatchNorm; use `torch.no_grad()` for inference.
  - **Fused Ops & Thread Hygiene**: Use `torch._foreach_lerp_` for EMA updates, reuse VRAM-resident features across `online`/`target` where possible, and cap `RAYON_NUM_THREADS=12` on high-vCPU hosts to prevent oversubscription.
  - **Clean Resumes**: Save and restore optimizer state (`opt.state_dict()`) alongside weights, and guard specialized replay pools with a minimum sample threshold before sampling.

---

## 4. Cloud GPU (Vast.ai) Operational & Billing Hygiene

- **Fast Provisioning & SSH**: Prefer Vast.ai's pre-cached official PyTorch template (`vastai/pytorch`, template hash `cd01fef018f5123708641836aaedffc7`) and pass `-o IdentitiesOnly=yes` with SSH keys.
- **Detached Runs, No Tight Polling**: Launch long training/eval jobs detached (`setsid ... > train.log 2>&1 < /dev/null &`) and inspect at meaningful milestones (early health check, midway, completion).
- **Mandatory Backup & Teardown**:
  1. `rsync` winning checkpoints and logs (`best_3ply.pt`, `metrics.csv`, `train.log`, etc.) to local `runs_gpu/<run-name>/`.
  2. **Destroy the GPU instance immediately once work finishes or pauses** (`yes | vastai destroy instance <ID> && vastai show instances`) and verify `Total: 0 instances` + remaining credit (`vastai show user`).

---

## 5. Repository Hygiene

- **Always update [EXPERIMENTS.md](EXPERIMENTS.md)** after every experiment — recording both wins and failed ablations with exact metrics, timestamps/updates, and root-cause takeaways.
- **Never commit regeneratable artifacts**: `target/`, `gpu/fast2048/target/`, `runs/`, `runs_gpu/`, `*.pt`, `*.bin`, `*.so`, `*.dylib`, `__pycache__/`, and `ai-2048-research*` must stay gitignored.
- **Never `git push` without explicit user permission.**
