# Pure-DL + RL 2048 Experiment Log

> **Strict Scientific Rules**: 100% pure Deep Learning + Reinforcement Learning trained from random initialization under standard 2048 rules — **zero N-tuple tables, zero external teachers, zero 2048-specific heuristics**. All final GPU comparisons are evaluated apples-to-apples on the **exact same 64 fresh unseen held-out games (`--eval-seed 777000000`)**.

---

## 1. Headline Results (Fixed `735k` Compact 4-Layer Control, `seed = 777,000,000`)

All 4 runs below share the exact same 4-layer Relational Transformer backbone (`d=128, h=8, L=4`, `735,361` params / `2.8 MB`; `759,616` params for 64-bin `v4.2`), trained from scratch on 1× RTX 4090:

| Model | Train Time / Updates | 1-ply Mean (`4k / 8k / 16k`) | 2-ply Mean (`4k / 8k / 16k`) | 3-ply `p=5e-3` Mean (`4k / 8k / 16k / 32k`) | 4-ply `p=8e-3` Mean (`4k / 8k / 16k / 32k`) | Max Score |
|---|---|---|---|---|---|---:|
| `v4-ScaleInv` (Baseline) | `50m` / `123k` | `81,718` (`65.6% / 28.1% / 0.0%`) | `152,773` (`92.2% / 64.1% / 15.6%`) | `228,659` (`95.3% / 82.8% / 46.9% / 0.0%`) | `270,794` (`95.3% / 85.9% / 57.8% / 7.8%`) | **`626,180`** |
| `v4.1-FastFloor` (Exp 1) | `25m` / `75k` | `46,672` (`39.1% / 6.2% / 0.0%`) | `111,886` (`90.6% / 53.1% / 0.0%`) | `171,266` (`96.9% / 81.2% / 21.9% / 0.0%`) | `184,239` (`96.9% / 79.7% / 28.1% / 0.0%`) | `366,984` |
| `v4.2-Ceiling` (Exp 2) | `65m` / `94k` | `65,922` (`70.3% / 17.2% / 0.0%`) | `117,653` (`85.9% / 50.0% / 7.8%`) | `181,170` (`95.3% / 81.2% / 21.9% / 0.0%`) | `241,541` (`95.3% / 92.2% / 56.2% / 0.0%`) | `384,976` |
| **`v4.3-Golden` (Synthesis)** | **`35m` / `87k`** | **`99,753` (`82.8% / 42.2% / 3.1%`)** | **`170,499` (`98.4% / 90.6% / 17.2%`)** | **`245,523` (`100.0% / 93.8% / 50.0% / 1.6%`)** | **`284,156` (`100.0% / 96.9% / 71.9% / 1.6%`)** | `522,304` |

### Summary of Gains (`v4-ScaleInv` 50m → `v4.3-Golden` 35m)
- **Speed**: **30% shorter wall-clock time** (`50m → 35m`) and **30% fewer updates** (`123k → 86.6k`) while beating `v4-ScaleInv` across **all four search depths (1/2/3/4-ply)**.
- **Floor**: Eliminated **100% of `<4k` deaths** at 3-ply and 4-ply (`64/64`, and `63/64 = 98.4%` at 2-ply) and cut **`<8k` deaths by 78%** at 4-ply (`9/64 → 2/64`, **`96.9%` 8k**; `90.6%` at 2-ply alone!).
- **16,384 Rate**: Jumped **`+14.1%p`** at 4-ply (**`57.8% → 71.9%` = 46/64**), reached **`50.0%` at 3-ply** with zero-shot 3-ply `32,768` (`504,412`), and achieved **pure 1-ply zero-search `16,384` (`3.1%`, 2/64, `99,753` mean)**.

---

## 2. Full Chronological Campaign Table

### Phase A — Pure-Rust CPU Discovery (Apple Silicon, `src/`)

| Run | Method | Model Size | Train Time / Moves | 1-ply Mean | 2-ply Mean | 3-ply / 4-ply Mean | Key Finding |
|---|---|---|---|---|---|---|---|
| *Archive AlphaZero* | Exact AlphaZero CNN (RTX 4090) | ~MB | 524k mv | `10,400` (`5.1% 2k`) | — | — | Historical reference |
| `relnet-v2-rl-5m` | 1-ply TD, `K=2` siblings | 384 KB | 5m / 686k | `11,128 → 4,469` | `15,192` | — | Collapsed (400× loss imbalance + `K=2` noise) |
| `relnet-v2-tdlam-5m` | 1-ply TD(0.85), `K=2` | 384 KB | 5m / 728k | `7,366` | `13,435` | — | Short 6.5-move horizon + `K=2` noise |
| `relnet-v2-exit-5m` | 2-ply Exact ExIt | 384 KB | 5m / 261k | `10,747` | `26,154` (`68.8% 2k`) | 3-ply: `31,244` (`12.5% 4k`) | First zero-collapse breakthrough; zero-shot 4096 |
| `relnet-v2-exit-scale-10m` | Fast Parallel ExIt (`gamma=0.995, lam=0.96`) | 384 KB | 10m / 1.67M | `20,243` (`50% 2k`) | `43,374` (`37.5% 4k`) | 3-ply: `55,856` (`68.8% 4k, 0% 8k`) | Confirmed `gamma=0.995` hard horizon cap right below 8k (`V=2,501 < 4,096`) |
| `relnet-v2-exit-g1-10m` | Undiscounted ExIt (`gamma=1.0, lam=1.0`) | 384 KB | 10m / 1.59M | `6,282` | `12,235` | — | Pure MC (`lam=1.0`) caused 112× higher loss (`1.456` vs `0.013`) |
| `relnet-v2-exit-g1-lam95-5m` | Undiscounted ExIt (`gamma=1.0, lam=0.95`) | 384 KB | 5m / 827k | `17,316` | `40,350 @ 3m → 24.5k` | — | 2.5× faster climb, then `max` overestimation drift |
| `relnet-v2-exit-cdq-g1-10m` | Clipped Double-Q ExIt | 384 KB | 10m / 1.34M | `12,348` | `30,286` | — | Fixed collapse, exposed frozen-snapshot Bellman stall (`+51 V/gen`) |
| `relnet-v2-td-g1-5m` | 12-Core Fresh Double-Q 4-Step TD (`gamma=1.0, Frontier=0.45`) | 384 KB | 5m / 5.43M | `22,539` | `52,201` (`68.8% 4k, 6.2% 8k`) | 3-ply: `72,787` (`100% 4k, 6.2% 8k`) | **1.09M mv/min**; 100% 4096 at 3-ply in 5m from scratch |
| `relnet-v2-td-g1-20m` | Continual `rel-td` (`tau=0.005, Frontier=0.55`) | 384 KB | 20m / 21.9M | `35,754` (`34.4% 4k`) | `83,306` (`37.5% 8k`) | 3-ply: `110,324` (`100% 4k, 43.8% 8k`) | 384 KB pure DL broke 110k & 43.8% 8192 |
| `relnet-v2-td-d64L4-scout-25m` | `d=64, L=4` + 2-Ply Frontier Scouts | 795 KB | 25m / 16.1M | `31,995` | `81,945` (`43.8% 8k`) | 3-ply: `112,407` (`100% 4k, 43.8% 8k`) | 10k-step ablation proved **RelNet beats 2D Conv GridNet 4.5× at 1-ply** (`17.8k` vs `3.7k`) |
| `relnet-v3-exact-td-10m` | `RelNet v3` (`+e_abs +DeepSets`) + **Exact 1-Step Expectimax TD** | 817 KB | 10m / 3.74M | `31,092` | `52,822` (`56.2% 4k`) | — | **4.3× higher sample efficiency, 15× lower loss (`0.0243` vs `0.364`)** via zero-variance exact expectation |
| `relnet-v3-exact-td-40m` | Stage 2 `RelNet v3` Exact-TD | 817 KB | 40m / 11.3M | `50,599` (`57.8% 4k`) | `91,438` (`100% 4k, 31.2% 8k`) | 3-ply: `100,520` (`37.5% 8k`) | Exposed `e_abs[13]` zero-shot wall at 8192 (`med=80.5k`) |
| `relnet-v3pure-exact-cdq-30m` | `RelNet v3-Pure` (`NO e_abs`) + `clip_dq=true` | 812 KB | Aborted @ 6m | `18,622` | `25,619` | — | `min(V_m, V_t)` injects `-10..-20/step` Jensen bias; under `gamma=1.0`, collapsed `V` 4× |
| `relnet-v3pure-exact-t02-30m` | `RelNet v3-Pure` + Exact-TD (`Huber delta=5k`) | 812 KB | 30m / 7.86M | `39,307` | `60,838` | 3-ply: `91,427` (`31.2% 8k`) | **Death-Blindness Discovery**: `V(doomed checkerboard) = +31,531` due to `Huber(5k)` gradient clipping + 0.2% terminal rate in uniform replay |
| `relnet-v3pure-strat-s2-30m` | Stage 2 + **Unclipped Huber (`delta=50k`) + 3-Pool Stratified Replay (`25% term`)** | 812 KB | 60m tot / 15.7M | `65,905` (`67.2% 4k, 10.9% 8k`) | `133,380` (`68.8% 8k, 6.2% 16k`) | 3-ply: `167,497` (`100% 8k, 6.2% 16k`); 4-ply: `174,030` (`12.5% 16k`) | **Death sensing fixed**; first pure-DL `16,384` (12.5% at 4-ply on 812 KB CPU model!) |

### Phase B — Hybrid Rust + PyTorch CUDA (1× RTX 4090, `gpu/`)

| Run | Method | Params / Size | Train Time / Updates | 1-ply (64g) | 2-ply (64g) | 3-ply `p=5e-3` (64g) | 4-ply `p=8e-3` (64g) | Key Finding |
|---|---|---|---|---|---|---|---|---|
| `relnet-v3pure-d128L4-40m` | `RelNet v3-Pure` (`rel_tok <= 15`) + Unclipped Huber + 3-Pool | `735k` / 2.8 MB | 40m / 94k | `103,403` (`43.8% 8k, 1.6% 16k`) | `144,154` (`6.2% 16k`) | 32g: `170,255` (`9.4–18.8% 16k`) | 16g: `187,047` | **Hidden `e_rel[14]` Cliff Discovery**: `2`-tiles mapped uniquely to `e_rel[14]` at `r_max=14`, causing a `-28,812` value cliff against `8192+8192 → 16384`! |
| **`relnet-v4-scaleinv-d128L4-50m`** | **`RelNet v4-ScaleInv` (`rel_tok <= 9`, zero `r_max/sum_log`, 3-Pool, `tau=0.015`)** | `735k` / 2.8 MB | 50m / 123k | `81,718` (`65.6% 4k, 28.1% 8k`) | `152,773` (`92.2% 4k, 64.1% 8k, 15.6% 16k`) | `228,659` (`95.3% 4k, 82.8% 8k, 46.9% 16k`) | **`270,794` (`95.3% 4k, 85.9% 8k, 57.8% 16k, 7.8% 32k`, `max 626k`)** | **50% 16k Milestone Broken!** 4.3× jump in `8k→16k` conversion + zero-shot `32,768` (5/64) |
| `relnet-v41-fastfloor-25m` | Exp 1: Bucketed CUDA Graphs + VRAM Reuse + D4 Dedup + 5-Pool (`+disagree +hard`) + `tau=0.024→0.010` + Polyak `eval_ema` | `735k` / 2.8 MB | 25m / 75k | `46,672` (`39.1% 4k`) | `111,886` (`90.6% 4k, 53.1% 8k`) | `171,266` (`100% 2k, 96.9% 4k, 81.2% 8k, 21.9% 16k`) | `184,239` (`96.9% 4k, 79.7% 8k, 28.1% 16k`) | **Speed + Floor proved (`4k 96.9%` in 25m, `2.6 GB` VRAM)**, **BUT** `hard_replay` + `tau=0.024` created overestimation feedback loop (`V=151k, loss=14.03`) |
| `relnet-v42-ceiling-s2-25m` | Exp 2: **64-Bin Jensen-Corrected Sqrt HL-Gauss** + Crunch 2-Step (`empty<=3→2`) + Clean 4-Pool (`no hard`) + Auto 3-Ply Scouts | `760k` / 2.9 MB | 40m+25m / 94k | `65,922` (`70.3% 4k, 17.2% 8k`) | `117,653` (`85.9% 4k, 50.0% 8k, 7.8% 16k`) | `181,170` (`95.3% 4k, 81.2% 8k, 21.9% 16k`) | **`241,541` (`95.3% 4k, 92.2% 8k = 59/64, 56.2% 16k, 0% 32k`, `max 385k`)** | **Loss rock-flat (`1.25–1.34` nats for 94k upd), `4k→8k = 96.7%`**, **BUT** sqrt bins widen to `8k–10k pts` at `150k–350k`, capping `32k` at `0%` |
| **`relnet-v43-golden-35m`** | **Synthesis (`v4.3-Golden`): FP32 Scalar Huber + CUDA Graphs + VRAM Reuse + D4 Dedup + Clean 4-Pool (`45/25/20/10`) + Polyak `eval_ema` + `num_envs=768, upd/step=2` + Auto 3-Ply Scouts (`>=130k, 120s`)** | **`735k` / 2.8 MB** | **`35m` / `87k`** | **`99,753` (`82.8% 4k, 42.2% 8k, 3.1% 16k`, `max 245.7k`)** | **`170,499` (`100% 2k, 98.4% 4k, 90.6% 8k, 17.2% 16k`)** | **`245,523` (`100% 4k, 93.8% 8k, 50.0% 16k, 1.6% 32k`, `max 504.4k`)** | **`284,156` (`med 290.5k, 100% 4k, 96.9% 8k, 71.9% 16k, 1.6% 32k`, `max 522.3k`)** | **ALL-TIME CHAMPION!** 30% faster than `v4-ScaleInv`, cut `<8k` deaths by 78%, jumped `16k` `+14.1%p`, first pure 1-ply `16,384`! |

---

## 3. Core Root-Cause Discoveries & Quantitative Laws

### A. Exact Bellman Propagation Velocity Law
Under undiscounted (`gamma = 1.0`) 1-step Exact-TD with target EMA `tau` and average per-move reward `r_step ≈ 25–34` pts:
$$\Delta V \approx (U \cdot \tau) \cdot r_{\text{step}}$$
- Empirically verified across `tau = 0.005`, `0.015`, `0.025`, and both `bs = 256` and `bs = 512`.
- **Consequence**: Doubling batch size (`256 → 512`) halves `upd/s`, cutting Bellman sweep velocity in half unless `tau` is increased — which destabilizes Double-Q (`tau = 0.04` spiked loss 17×). Keeping `bs = 256` with high `upd/s` (`~46–50 upd/s`) is strictly superior.

### B. The Hidden `e_rel[14]` Scale-Leakage Cliff (Why `v4-ScaleInv` 4.3×'d `8k → 16k`)
- With `rel_tok = 1 + min(r_max - v, 14)`, a `2`-tile (`v = 1`) mapped uniquely to `e_rel[12]` when `r_max = 12` (4096), `e_rel[13]` when `r_max = 13` (8192), and **`e_rel[14]`** when `r_max = 14` (16384) — acting as a secret `e_abs` lookup!
- Causal probing on `relnet-v3pure-d128L4-40m` revealed `e_rel[14]` dropped predicted value by **`-28,812`** when merging `8192 + 8192 → 16384` (net `-12,428` even after `+16,384` merge reward!), causing 6 of the top 8 2-ply games to hold **two `8192` tiles** while refusing to merge.
- **Fix (`v4-ScaleInv`)**: Cap `rel_tok = 1 + min(r_max - v, 8)` (`0..9`) and zero `r_max_norm / sum_log_norm` scalars (`low_tok` + `diff_category` preserve 100% of small-tile merge geometry). Every board from `1024` through `32768` shares identical token distributions.

### C. Death Blindness & Overestimation Feedback Loops
1. **Death Blindness (`V(doomed) = +31,531 → +31`)**: Fixed by widening Huber `delta` from `5.0 → 50.0` (50k pts, unclipped) + reserving **25% `term_replay`** (last 12 moves before every episode death).
2. **`hard_replay` Overestimation Loop (`v4.1-FastFloor`)**: Sampling top-12.5% TD-error outliers into `hard_replay` (10% of batch) with `tau = 0.024` selectively amplified positive maximization-bias spikes (`V → 151k`, `loss → 14.03`). Removing `hard_replay` while keeping **`10% disagree_replay` (`1-ply ≠ 2-ply/3-ply` mistake + correct pairs)** immediately cut loss in half (`0.19 → 0.10` at 8m) and raised 4-ply `8k` to `96.9%`.

### D. Sqrt-Space HL-Gauss Jensen Correction & High-Tile Resolution Trade-off (`v4.2-Ceiling`)
- Mapping `z = sqrt(max(V, 0)/1000 + 1) - 1` onto 64 bins (`z ∈ [0, 20]`, `V ∈ [0, 440k]`) incurs a quadratic Jensen bias `E[(z+1)^2 - 1] = V/1000 + (σ^2 + Δz^2/12)` (`+65.1 pts/step` -> `+97k` hallucination over 1,500 sweeps!).
- Subtracting `var_eff = σ^2 + Δz^2/12` from bin support values eliminated Jensen drift to **`±0.0 pts`** across `[5k, 400k]`, keeping cross-entropy loss flat (`1.25–1.34` nats for 94k updates) and achieving **`92.2%` 8k (`96.7%` 4k→8k)**.
- However, sqrt bins widen from `~700 pts` near `V=0` to **`8,000–10,000 pts`** near `V=250k`, limiting `16k → 32k` sub-1k-pt comparison precision (`0% 32k, max 385k`). Continuous FP32 scalar (`v4.3-Golden`) retains sub-point resolution everywhere.

### E. RTX 4090 System Bottlenecks Eliminated (`gpu/train_gpu.py`, `gpu/fast2048/src/lib.rs`)
1. **Host `uint8 → int64` Cast Bug**: `.to(device, dtype=torch.long)` cast `edges` `[B, 16, 16]` on CPU before PCIe transfer (8× larger unpinned synchronous copy). Changing to `.to(device, non_blocking=True).int()` restored true async DMA and cut VRAM index bandwidth 2×.
2. **VRAM Feature Reuse (`exact_ctx_copy_win_uids`)**: Eliminated duplicate CPU winner feature extraction and 2nd H2D upload by indexing VRAM-resident `unique` features directly for `target_net`.
3. **Bucketed CUDA Graphs (`mode="reduce-overhead"`)**: Eliminated ~15 ms/step CPU kernel-launch latency on slow Xeon hosts (`bs=256` backward `17.71 ms → 6.54 ms`, inference `840k boards/sec`, VRAM `22.9 GB → 2.4 GB`).
4. **Fused EMA (`torch._foreach_lerp_`)**: Reduced 136 per-parameter Python kernel launches from `5.2 ms → ~0.1 ms`.

---

## 4. Open Next-Step Directions (For Future Sessions)
1. **Longer `v4.3-Golden` Schedule (`50–60m`, `120k–150k` updates)**: `v4.3-Golden` stopped at `35m` (`V = 28.2k` vs `v4-ScaleInv`'s `V = 45.0k`); deeper `V` propagation should convert `71.9% 16k` into **`15–25%+ 32,768`**.
2. **Vernier Caliper Hybrid Value Head (`HL-64 Coarse + Scalar Fine Residual`)**: Combine `v4.2`'s rock-steady 64-bin distributional stability (`96.7% 4k→8k`) with a small continuous FP32 residual head (`±5,000 pts`) for unlimited local precision at `16k → 32k`.
3. **Asymmetric Expectile Regression (`τ ≈ 0.65–0.75`) / Risk-Aware Search**: Counteract 1-ply pessimism on tight high-reward boards by training toward upper-quantile skilled-play potential rather than average-play return.
