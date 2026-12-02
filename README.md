# Pure Deep Learning + RL 2048 (`RelNet v4.3-Golden`)

A **100% pure Deep Learning + Reinforcement Learning** 2048 agent trained strictly from random initialization under standard 2048 rules — **zero N-tuple lookup tables, zero external teachers, and zero 2048-specific heuristics**.

Using a compact **`735,361`-parameter (`2.8 MB`)** D4-equivariant, scale-invariant Relational Transformer (`RelNet v4.3-Golden`), trained in **35 minutes** on a single RTX 4090, the agent achieves on **64 fresh held-out games (`seed = 777,000,000`)**:

- **1-ply (zero search)**: `99,753` mean | `82.8%` 4096 | `42.2%` 8192 | **`3.1%` 16384** (`max 245,732`)
- **2-ply**: `170,499` mean | `100.0%` 2048 | **`98.4%` 4096** | **`90.6%` 8192** | `17.2%` 16384
- **3-ply (`p=5e-3`)**: `245,523` mean | **`100.0%` 4096** | **`93.8%` 8192** | **`50.0%` 16384** | **`1.6%` 32768** (`max 504,412`)
- **4-ply (`p=8e-3`)**: **`284,156` mean** | **`290,482` median** | **`100.0%` 4096 (`64/64`)** | **`96.9%` 8192 (`62/64`)** | **`71.9%` 16384 (`46/64`)** | **`1.6%` 32768** (`max 522,304`)

*(Note: our earlier 50-minute baseline `v4-ScaleInv` with the exact same `735,361` params also reached `57.8%` 16384 and `7.8%` zero-shot 32768 (`max 626,180`). See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete campaign log and causal discoveries.)*

---

## Key Architectural & RL Recipe (`RelNet v4.3-Golden`)

### 1. Strictly D4-Equivariant & Scale-Invariant Relational Transformer (`gpu/relnet_cuda.py`)
- **Backbone**: `d_model = 128`, `n_heads = 8`, `layers = 4` (`735,361` params, `2.8 MB` FP32).
- **Exact Scale Invariance (`rel_tok <= 9`)**:
  - Each cell receives `rel_tok = 0` (empty) or `1 + min(r_max - rank, 8)` (`1..9`), `low_tok ∈ {0..3}` (`0` = empty, `1` = rank 1, `2` = rank 2, `3` = rank ≥ 3), and D4-invariant positional role `pos_role ∈ {corner, edge, center}`.
  - All absolute scale scalars (`r_max`, `sum_log`) are zeroed (`scalars = [0.0, empty/16.0, 0.0]`), making `1024..32768` boards mathematically identical in token space and completely eliminating out-of-distribution value cliffs at `8192+8192 → 16384` and `16384+16384 → 32768`.
- **Relational Multi-Head Attention (`16 × 16`)**:
  - Every cell pair `(i, j)` carries a D4-invariant edge token (`0..99`) encoding Manhattan/grid relation (same cell, orthogonal adjacent, same row/col, diagonal, other) × signed rank-difference category.
  - Edge tokens inject both attention score bias `b_edge[100, H]` and relational value vectors `u_edge[100, H, Hd]`.
- **Readout**: Final RMSNorm → D4-invariant Role-Stratified Pooling (`corner/edge/center` means + global max + `empty/16`) MLP + DeepSets per-cell additive branch. Strict IEEE FP32 D4 8-symmetry invariance verified to `rel = 6.02e-07`.

### 2. Exact 1-Step Expectimax Double-Q TD + Clean 4-Pool Stratified Replay
- **Undiscounted (`gamma = 1.0`) Exact 1-Step Expectimax TD**: For every sampled afterstate `s`, expands all exact `2 × empty` spawn outcomes `(pos, {2: 0.9, 4: 0.1})` and takes the exact expectation over `max_a (r + V_target(after'))` with Double-Q action selection (`online` picks `argmax`, `target` evaluates winner).
- **Unclipped Huber Loss (`delta = 50.0` in 1,000-pt units = `50,000` pts)**: Prevents gradient clipping on terminal death states (`V ≈ 0`), reducing doomed-board hallucination from `+31,531` down to `+31`.
- **Clean 4-Pool Stratified Replay (`--no-hard-replay`)**:
  - `45%` uniform `replay` (with gentle 1-in-4 off-policy sibling grounding)
  - `25%` `term_replay` (last 12 moves before every episode death)
  - `20%` dynamic top-frontier `high_replay` (boards within `top_bucket - 3`)
  - `10%` `disagree_replay` (exact `1-ply ≠ 2-ply/3-ply` mistake + correct-move pairs collected for free from periodic scouts)
- **Cosine Target EMA (`tau = 0.016 → 0.006`) + Ultra-Smooth Polyak Evaluation EMA (`eval_tau = 0.001`)**.
- **Auto-Promoted Frontier Scouts**: Periodic `2-ply` scouts automatically promote to `3-ply` (`p = 8e-3`) once `2-ply mean >= 130,000`, populating `16k+8k → 32k` frontier states and `1-ply ≠ 3-ply` disagreement pairs.

### 3. Hybrid Rust + PyTorch CUDA Throughput Engineering (`gpu/fast2048/`)
- **64-bit Bitboard Engine + 65,536-entry Slide LUTs** (`223M` moves/sec) with branchless `Board::canonical_d4()` deduplication (`~40%` fewer unique leaves).
- **Rayon-Parallel `ExactCtx` Expansion** + **VRAM Feature Reuse (`win_src_uids`)** eliminating duplicate CPU feature extraction and PCIe uploads for `target_net`.
- **Async Pinned `uint8` DMA → GPU `int32`** (8× lower PCIe bandwidth than host `int64` casting).
- **Bucketed CUDA Graphs (`torch.compile(mode="reduce-overhead")`, buckets `{512, 1024, 2048, 4096, 8192}`)** + fused `torch._foreach_lerp_` EMA → `> 1,000,000` moves/min, `~46 upd/s`, `2.4 GB` VRAM, and `~840k` boards/sec inference on RTX 4090.

---

## Repository Structure

```text
.
├── README.md                 # Project overview and usage
├── AGENTS.md                 # Research methodology, invariants, CUDA & GPU billing guide
├── EXPERIMENTS.md            # Complete chronological experiment log & root-cause analyses
├── Cargo.toml / build.rs     # Pure-Rust CPU crate (RelNet v2/v3, GridNet, N-tuple baseline)
├── src/
│   ├── engine.rs             # 64-bit bitboard 2048 engine & LUTs
│   ├── search.rs / eval.rs   # Multi-ply Expectimax search & deterministic evaluator
│   ├── relnet.rs             # Pure-Rust RelNet (CPU Apple Silicon / SIMD)
│   ├── reltrain.rs           # CPU ExIt / Fresh TD / Exact-TD trainer
│   ├── gridnet.rs / gridtrain.rs # 2D ConvNet ablation baseline
│   ├── ntuple.rs / train.rs  # Classical N-tuple reference (not used by RelNet)
│   └── main.rs               # CPU CLI entrypoint
└── gpu/
    ├── fast2048/             # Rust cdylib (`libfast2048.so`) for RTX 4090 hybrid trainer
    │   ├── Cargo.toml
    │   └── src/lib.rs        # D4-dedup EnvPool, Rayon ExactCtx, CrunchCtx, Lockstep 1-4 ply EvalPool
    ├── relnet_cuda.py        # RelNetV3Pure (scalar & Jensen-corrected 64-bin HL-Gauss heads)
    └── train_gpu.py          # PyTorch CUDA trainer & clean multi-ply held-out evaluator
```

---

## Quickstart (GPU — Recommended)

### 1. Build Native Rust Bitboard Library (`libfast2048`)
```bash
cd gpu/fast2048
cargo build --release
```

### 2. Verify Strict FP32 D4 Symmetry Invariance & Throughput
```bash
cd gpu
RAYON_NUM_THREADS=12 python train_gpu.py --self-test --d-model 128 --n-heads 8 --layers 4 --bf16 --compile
```

### 3. Reproduce `RelNet v4.3-Golden` (35 min on 1× RTX 4090)
```bash
cd gpu
RAYON_NUM_THREADS=12 python -u train_gpu.py \
  --out runs_gpu/relnet-v43-golden-35m \
  --d-model 128 --n-heads 8 --layers 4 --num-bins 0 --crunch-empty 0 --no-hard-replay \
  --bf16 --compile --chunk-size 8192 \
  --num-envs 768 --batch-size 256 --updates-per-step 2 \
  --replay-cap 500000 --term-cap 100000 --high-cap 100000 \
  --gamma 1.0 --ema-tau 0.016 --ema-tau-min 0.006 --eval-tau 0.001 --frontier-frac 0.50 \
  --lr 0.0005 --lr-min 0.00002 --weight-decay 0.0001 \
  --scout-games 24 --scout-ply 2 --scout-every-secs 120 --scout-auto-3ply 130000 \
  --max-secs 2100 --eval-every-secs 240 --eval-1ply 64 --eval-2ply 32 --eval-3ply 16 --eval-3ply-every 2 --min-prob 0.005
```

### 4. Clean 64-Game Held-Out Evaluation (`seed = 777,000,000`)
```bash
cd gpu
RAYON_NUM_THREADS=12 python -u train_gpu.py \
  --eval-only runs_gpu/relnet-v43-golden-35m/best_3ply.pt \
  --bf16 --compile --chunk-size 8192 \
  --eval-seed 777000000 --eval-1ply 64 --eval-2ply 64 --eval-3ply 64 --eval-4ply 64 \
  --min-prob 0.005 --min-prob-4ply 0.008
```

### Optional: Pure-Rust CPU Training (`src/`)
```bash
cargo build --release
./target/release/ai-2048 --help
```

---

## Notes on Reproducibility & Artifacts
- Checkpoints (`*.pt`, `*.bin`), Rust build directories (`target/`), and raw training logs (`runs/`, `runs_gpu/`) are intentionally excluded from git as regeneratable artifacts.
- All experiment numbers, causal diagnostics, and exact hyperparameter configurations are preserved in [EXPERIMENTS.md](EXPERIMENTS.md).
