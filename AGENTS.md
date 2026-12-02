# AGENTS.md — Research & Engineering Guide for Pure-DL + RL 2048

This document encodes the scientific principles, debugging workflow, mathematical invariants, and GPU operational rules that produced **`RelNet v4.3-Golden`** (`735,361` params / `2.8 MB`, **`71.9%` 16,384**, **`96.9%` 8,192**, **`100.0%` 4,096** on 64 held-out games in 35 minutes on 1× RTX 4090).

Follow this guide so every future experiment compounds knowledge instead of repeating solved mistakes.

---

## 1. Mission & Non-Negotiable Constraints

1. **100% Pure Deep Learning + RL from Random Initialization**:
   - Standard 2048 rules (`2` spawns with `p = 0.9`, `4` spawns with `p = 0.1`, uniform over empty cells).
   - **Strictly forbidden**: N-tuple lookup tables, external teachers / distillation from classical solvers, or 2048-specific hand-crafted reward/evaluation heuristics (no snake bonuses, corner rewards, monotonicity scores, merge shaping, or hand-tuned survival terms).
   - **Allowed**: General neural architectures (Transformers, DeepSets, D4 equivariance, relative/scale-invariant representations), general RL algorithms (Exact Expectimax TD, Double-Q, HL-Gauss/distributional heads, Expectile regression, stratified replay, Polyak EMA), and exact standard-rules game-tree search (1–4 ply Expectimax).
2. **Apples-to-Apples Scientific Control**:
   - Keep the compact `d=128, h=8, L=4` (`735k` params) model fixed when iterating on the RL recipe so every gain is cleanly attributable to the recipe, not parameter bloat.
   - Always evaluate final checkpoints on the **exact same 64 unseen deterministic held-out games**:
     ```bash
     RAYON_NUM_THREADS=12 python -u train_gpu.py \
       --eval-only <ckpt.pt> --bf16 --compile --chunk-size 8192 \
       --eval-seed 777000000 --eval-1ply 64 --eval-2ply 64 --eval-3ply 64 --eval-4ply 64 \
       --min-prob 0.005 --min-prob-4ply 0.008
     ```
3. **Never Modify External Archives**: If `ai-2048-research/` exists in the workspace, treat it as read-only reference material and keep it ignored by git.

---

## 2. Research Methodology: Bottleneck-First Causal Debugging

Do not tune hyperparameters blindly or jump straight to scaling model size when performance plateaus. Follow this loop:

1. **Diagnose with a 10-Second Causal Probe Before Changing Code**:
   - When a model stalls at a tile boundary (`4k`, `8k`, `16k`, `32k`), inspect its **actual predicted values `V(s)`** on targeted diagnostic boards:
     - Almost-dead / 1-empty / dead checkerboards (tests death sensing).
     - Identical board structure scaled across `r_max = 9..15` (`512..32768`) (tests scale invariance & OOD cliffs).
     - Pre-merge vs post-merge pairs (`8192+8192 → 16384`, `16384+16384 → 32768`) (tests merge hesitation).
   - When throughput (`upd/s` or GPU util) is below expectation, write a **40-step per-line millisecond micro-profiler** (`sample`, `expand`, `extract`, `gpu_m`, `select`, `gpu_t`, `reduce`, `bwd`, `ema`, `hard`) instead of guessing.
2. **Check the Quantitative Laws Before Launching a GPU Run**:
   - **Bellman Propagation Velocity Law (`gamma = 1.0`)**:
     $$\Delta V \approx (U \cdot \tau) \cdot r_{\text{step}}, \qquad r_{\text{step}} \approx 25\text{–}34\text{ pts}$$
     Always compute expected `U = upd/s × max_secs` and total Bellman sweeps `U × tau_avg` *before* starting training. If `U × tau_avg < 1,000`, `V` cannot physically propagate deep enough for strong `16k/32k` endgame play.
   - **Jensen Drift Check for Nonlinear Value Transforms**:
     Under `gamma = 1.0`, any per-step bias of even `+50 pts` compounds to `+50,000+ pts` over `1,000` sweeps. Always write a 1-second numerical script verifying `E[v(z)] - y == ±0.0` across `[5k, 400k]` (for example, sqrt-space HL-Gauss requires subtracting `σ² + Δz²/12` from bin support values).
3. **Mandatory Pre-Flight Verification**:
   - After any Rust change: `cd gpu/fast2048 && cargo build --release` (zero warnings).
   - After any Python model/loss change: run `--self-test` verifying **strict IEEE FP32 D4 8-symmetry invariance (`rel < 1e-4`, TF32 disabled during the check)** and finite non-zero backward gradients.
   - Before any 25–50m training run: run a **45–55s live smoke test** (`--max-secs 50 --scout-games 0`) to verify zero CUDA Graph / tensor-aliasing errors, clean initial `V` (no uniform-prior overestimation), clean `loss`, and real `upd/s`.
4. **Fail Fast & Document Everything**:
   - If a run clearly violates a known law (e.g., `loss` exploding 10×+, `V` spiraling >2.5× above actual score, or `upd/s` halved by a launch bottleneck), stop early, diagnose the root cause, log both the failure and the cause in `EXPERIMENTS.md`, and pivot.

---

## 3. Hard-Won Architectural & RL Invariants (Do Not Break)

### Preserve These Proven Winners
- **Exact Scale Invariance (`rel_tok <= 9`, zero `r_max`/`sum_log` scalars)**:
  - `rel_tok = 0` (empty) or `1 + min(r_max - v, 8)` (`1..9`), paired with `low_tok ∈ 0..3` and pairwise `edges[0..99]`.
  - **Why**: Uncapped `rel_tok` (up to `15`) leaks absolute `r_max` through `2`-tiles (`1 + 14 - 1 = 14`), creating a `-28,812` OOD value cliff on `8192+8192 → 16384`.
- **Exact D4 8-Symmetry Equivariance/Invariance**:
  - `pos_role ∈ {corner, edge, center}`, D4-invariant pairwise edge tokens, Role-Stratified Pooling + DeepSets per-cell additive branch, and `Board::canonical_d4()` deduplication (`~40%` fewer leaves).
- **Zero Probability-Loss Bias in Pruned Expectimax**:
  - Whenever a spawn branch is pruned (`p < min_prob`), ALWAYS add `pruned_prob * max(V(after), 0)` fallback instead of dropping its probability mass. Dropping mass makes risky branches look artificially worse/better and corrupts 3/4-ply and 2-step targets.
- **Unclipped Huber Loss (`delta = 50.0` in 1k-pt units) + 25% `term_replay`**:
  - Keeps terminal death gradients unclipped and grounds `V(doomed) ≈ 0` (`+31` vs `+31,531` with `delta=5.0`).
- **Clean 4-Pool Stratified Replay (`--no-hard-replay`)**:
  - `45% uniform` (with 1-in-4 gentle off-policy sibling grounding) + `25% term_replay` + `20% high_replay` (`top_bk - 3`) + `10% disagree_replay` (`1-ply ≠ 2-ply/3-ply` mistake + correct pairs). Specialized pools activate only once `len >= 2048`.
- **Smooth Target EMA (`tau = 0.016 → 0.006`) + Polyak Evaluation EMA (`eval_tau = 0.001`)**.
- **Auto-Promoted 3-Ply Frontier Scouts (`--scout-auto-3ply 130000`, `--scout-every-secs 120`, `--scout-games 24`)**:
  - Balances scout wall-clock overhead (~30%) with high-tile `16k+8k → 32k` trajectory & `1-ply ≠ 3-ply` disagreement supply.

### Known Anti-Patterns (Avoid Re-Introducing)
1. **`clip_dq = true` (`min(V_online, V_target)`)**: Injects `-10..-20/step` negative Jensen bias that collapses `V` 4× under `gamma = 1.0`. Use standard Double-Q (`online` argmax, `target` evaluation) instead.
2. **`hard_replay` (top TD-error outlier mining) with scalar regression**: Creates a runaway positive overestimation feedback loop (`V → 151k`, `loss → 14.0`). Keep `--no-hard-replay`.
3. **Single-Q Multi-Step Target (`CrunchCtx` using `eval_target` for both `max` and evaluation)**: Injects double maximization bias and halves `upd/s` (`50 → 26 upd/s`). Only use 2-step targets if Double-Q decoupled and amortized to preserve `upd/s`.
4. **Coarse Sqrt-Space Fixed Bins Alone (`v4.2-Ceiling`)**: Excellent floor (`8k 92.2%`, flat `loss = 1.28`), but `8k–10k pt` bin widths at `V = 150k–350k` cap `32k` at `0%`. If revisiting distributional heads, pair with a fine continuous scalar residual ("Vernier Caliper": `E_HL64 + ΔV_scalar`).
5. **`batch_size = 512` over `256`**: Halves Bellman sweeps/sec on Exact-TD without proportional benefit (exact expectation over all spawns is already ultra-low variance).
6. **Resume Without `opt.state_dict()`**: Causes AdamW moment shock; always save and restore `opt.state_dict()` and keep pool activation threshold `>= 2048`.

---

## 4. CUDA & Rust Performance Rules (`gpu/`)

- **Async `uint8` DMA → GPU `int32`**: NEVER call `buf.edges_t.to(device, dtype=torch.long)` (it casts `uint8 → int64` on CPU first, breaking pinned memory and transferring 8× more bytes synchronously). Always use `buf.edges_t[s:e].to(device, non_blocking=True)` into pre-allocated `int32` GPU buffers.
- **Bucketed CUDA Graphs (`mode="reduce-overhead"`)**: Essential on cloud hosts with slower/throttled CPUs (`bs=256` train step `17.7 ms → 6.5 ms`, inference `840k boards/sec`, VRAM `22.9 GB → 2.4 GB`). Always call `torch.compiler.cudagraph_mark_step_begin()` before each graph call and use fixed bucket sizes `(512, 1024, 2048, 4096, 8192)`.
- **Never Toggle `.eval()` / `.train()` Inside the Loop**: `RelNetV3Pure` has zero Dropout and zero BatchNorm; toggling modes invalidates `torch.compile` Dynamo guards on every step. Use `torch.no_grad()` for inference.
- **VRAM Feature Reuse (`exact_ctx_copy_win_uids`)**: Index VRAM-resident `unique` features directly for `target_net` instead of re-extracting and re-uploading winner boards.
- **Fused EMA (`torch._foreach_lerp_`)**: Never loop over parameters in Python for EMA updates (`5.2 ms → 0.1 ms`).
- **Rayon Thread Cap**: Always export `RAYON_NUM_THREADS=12` on high-vCPU cloud instances to avoid thread oversubscription.

---

## 5. Cloud GPU (Vast.ai) Operational & Billing Hygiene

- **Template & SSH**: Prefer Vast.ai's pre-cached official PyTorch template (`vastai/pytorch`, template hash `cd01fef018f5123708641836aaedffc7`) for fast ~60s boot. Always pass `-o IdentitiesOnly=yes` with SSH keys to avoid `Too many authentication failures`.
- **No Tight Polling**: Run long training/evaluation jobs detached (`setsid ... > train.log 2>&1 < /dev/null &`) and check on meaningful intervals (`t=240s` early health check, midway, completion).
- **Mandatory Backup & Teardown**:
  1. Immediately `rsync` winning checkpoints (`best_3ply.pt`, `best_2ply.pt`, `best.pt`, `metrics.csv`, `train.log`) to local `runs_gpu/<run-name>/`.
  2. **Destroy the GPU instance the moment work finishes or pauses** (`yes | vastai destroy instance <ID> && vastai show instances`) and verify `Total: 0 instances` + remaining credit (`vastai show user`). Never leave a rented GPU idle.

---

## 6. Repository Hygiene

- **Update `EXPERIMENTS.md`** after every completed experiment (wins AND failed ablations with exact numbers and root causes).
- **Never commit regeneratable artifacts**: `target/`, `gpu/fast2048/target/`, `runs/`, `runs_gpu/`, `*.pt`, `*.bin`, `*.so`, `*.dylib`, `__pycache__/`, `ai-2048-research*` must remain gitignored.
- **Never `git push` without explicit user permission.**
