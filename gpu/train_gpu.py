"""High-throughput RTX 4090 Pure-DL + RL trainer & evaluator for RelNet v3-Pure.

Combines native Rust bitboard/Expectimax expansion (`libfast2048.so`) with
PyTorch CUDA Tensor Cores (`torch.compile` + BF16/TF32).
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from relnet_cuda import RelNetV3Pure, SCALAR_SCALE, ema_update_, unclipped_huber_loss


# ---- ctypes Binding to libfast2048 ----

def load_fast2048(lib_path: str | None = None) -> ctypes.CDLL:
    if lib_path is None:
        base = Path(__file__).resolve().parent / "fast2048" / "target" / "release"
        for name in ("libfast2048.so", "libfast2048.dylib"):
            cand = base / name
            if cand.exists():
                lib_path = str(cand)
                break
        if lib_path is None:
            raise FileNotFoundError(f"Could not find libfast2048 in {base}")
    lib = ctypes.CDLL(lib_path)

    c_vp = ctypes.c_void_p
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_sz = ctypes.c_size_t
    c_u8 = ctypes.c_uint8
    c_u64 = ctypes.c_uint64
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double

    lib.fast2048_init.argtypes = []
    lib.fast2048_init.restype = None

    lib.extract_features_batch.argtypes = [c_u64p, c_sz, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.extract_features_batch.restype = None

    lib.env_pool_new.argtypes = [c_sz, c_sz, c_sz, c_sz, c_f64, c_u64]
    lib.env_pool_new.restype = c_vp
    lib.env_pool_free.argtypes = [c_vp]
    lib.env_pool_free.restype = None
    lib.env_pool_propose.argtypes = [c_vp]
    lib.env_pool_propose.restype = c_sz
    lib.env_pool_extract_cands.argtypes = [c_vp, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.env_pool_extract_cands.restype = None
    lib.env_pool_step.argtypes = [c_vp, c_f32p, c_f32, c_f64]
    lib.env_pool_step.restype = None
    lib.env_pool_sample_batch.argtypes = [c_vp, c_sz, c_u64p]
    lib.env_pool_sample_batch.restype = c_sz
    lib.env_pool_push_hard.argtypes = [c_vp, c_u64p, c_sz]
    lib.env_pool_push_hard.restype = None
    lib.env_pool_sample_scout_starts.argtypes = [c_vp, c_sz, c_u64p, c_u8p]
    lib.env_pool_sample_scout_starts.restype = None
    lib.env_pool_info.argtypes = [c_vp, c_u64p]
    lib.env_pool_info.restype = None
    lib.env_pool_extra_info.argtypes = [c_vp, c_u64p]
    lib.env_pool_extra_info.restype = None

    lib.exact_ctx_new.argtypes = []
    lib.exact_ctx_new.restype = c_vp
    lib.exact_ctx_free.argtypes = [c_vp]
    lib.exact_ctx_free.restype = None
    lib.exact_ctx_expand.argtypes = [c_vp, c_u64p, c_sz]
    lib.exact_ctx_expand.restype = c_sz
    lib.exact_ctx_extract_unique.argtypes = [c_vp, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.exact_ctx_extract_unique.restype = None
    lib.exact_ctx_select_winners.argtypes = [c_vp, c_f32p, c_f64]
    lib.exact_ctx_select_winners.restype = c_sz
    lib.exact_ctx_copy_win_uids.argtypes = [c_vp, c_u32p]
    lib.exact_ctx_copy_win_uids.restype = None
    lib.exact_ctx_extract_winners.argtypes = [c_vp, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.exact_ctx_extract_winners.restype = None
    lib.exact_ctx_reduce.argtypes = [c_vp, c_f32p, c_f64, c_f32p]
    lib.exact_ctx_reduce.restype = None

    lib.crunch_ctx_new.argtypes = []
    lib.crunch_ctx_new.restype = c_vp
    lib.crunch_ctx_free.argtypes = [c_vp]
    lib.crunch_ctx_free.restype = None
    lib.crunch_ctx_expand.argtypes = [c_vp, c_u64p, c_sz, ctypes.c_uint32, c_f64]
    lib.crunch_ctx_expand.restype = c_sz
    lib.crunch_ctx_extract_unique.argtypes = [c_vp, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.crunch_ctx_extract_unique.restype = None
    lib.crunch_ctx_reduce.argtypes = [c_vp, c_f32p, c_f64, c_f32p]
    lib.crunch_ctx_reduce.restype = None

    lib.eval_pool_new.argtypes = [c_sz, c_u8, c_f64, c_u64, c_u64p, c_u8p, c_u8]
    lib.eval_pool_new.restype = c_vp
    lib.eval_pool_free.argtypes = [c_vp]
    lib.eval_pool_free.restype = None
    lib.eval_pool_expand.argtypes = [c_vp]
    lib.eval_pool_expand.restype = c_sz
    lib.eval_pool_extract_leaves.argtypes = [c_vp, c_u8p, c_u8p, c_u8p, c_f32p]
    lib.eval_pool_extract_leaves.restype = None
    lib.eval_pool_step.argtypes = [c_vp, c_f32p]
    lib.eval_pool_step.restype = c_sz
    lib.eval_pool_summary.argtypes = [c_vp, c_u32p, c_u32p, c_u32p, c_u8p, c_u64p]
    lib.eval_pool_summary.restype = None
    lib.eval_pool_drain_to_env.argtypes = [c_vp, c_vp, c_u64p]
    lib.eval_pool_drain_to_env.restype = None

    lib.fast2048_init()
    return lib


class FeatureHostBuf:
    """Auto-growing pinned-memory host buffer for zero-overhead Rust -> GPU feature transfer."""

    def __init__(self, init_cap: int = 8192, pin: bool = True):
        self.pin = pin and torch.cuda.is_available()
        self.cap = 0
        self.rel_t: torch.Tensor
        self.low_t: torch.Tensor
        self.edges_t: torch.Tensor
        self.scalars_t: torch.Tensor
        self.rel_np: np.ndarray
        self.low_np: np.ndarray
        self.edges_np: np.ndarray
        self.scalars_np: np.ndarray
        self.ensure(init_cap)

    def ensure(self, n: int) -> None:
        if n <= self.cap:
            return
        new_cap = max(n, max(self.cap * 2, 1024))
        self.cap = new_cap
        self.rel_t = torch.empty((new_cap, 16), dtype=torch.uint8, pin_memory=self.pin)
        self.low_t = torch.empty((new_cap, 16), dtype=torch.uint8, pin_memory=self.pin)
        self.edges_t = torch.empty((new_cap, 16, 16), dtype=torch.uint8, pin_memory=self.pin)
        self.scalars_t = torch.empty((new_cap, 3), dtype=torch.float32, pin_memory=self.pin)
        self.rel_np = self.rel_t.numpy()
        self.low_np = self.low_t.numpy()
        self.edges_np = self.edges_t.numpy()
        self.scalars_np = self.scalars_t.numpy()

    def ptrs(self):
        return (
            self.rel_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.low_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.edges_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.scalars_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )


BUCKETS = (512, 1024, 2048, 4096, 8192)


def _pick_bucket(n: int, chunk_size: int) -> int:
    for b in BUCKETS:
        if b >= n and b <= chunk_size:
            return b
    return chunk_size


class GpuScratchBuf:
    """Reusable static-capacity GPU buffers for bucketed CUDA-Graph inference (zero allocator churn)."""

    def __init__(self, cap: int, device: torch.device):
        self.cap = cap
        self.device = device
        self.rel = torch.zeros((cap, 16), dtype=torch.int32, device=device)
        self.low = torch.zeros((cap, 16), dtype=torch.int32, device=device)
        self.edges = torch.zeros((cap, 16, 16), dtype=torch.int32, device=device)
        self.scalars = torch.zeros((cap, 3), dtype=torch.float32, device=device)

    def ensure(self, n: int) -> None:
        if n <= self.cap:
            return
        new_cap = max(n, self.cap * 2)
        self.cap = new_cap
        self.rel = torch.zeros((new_cap, 16), dtype=torch.int32, device=self.device)
        self.low = torch.zeros((new_cap, 16), dtype=torch.int32, device=self.device)
        self.edges = torch.zeros((new_cap, 16, 16), dtype=torch.int32, device=self.device)
        self.scalars = torch.zeros((new_cap, 3), dtype=torch.float32, device=self.device)


def _cg_mark() -> None:
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
        torch.compiler.cudagraph_mark_step_begin()


@torch.no_grad()
def eval_host_buf(
    model: torch.nn.Module,
    buf: FeatureHostBuf,
    n: int,
    device: torch.device,
    use_bf16: bool,
    chunk_size: int = 8192,
    scratch: GpuScratchBuf | None = None,
    use_buckets: bool = False,
) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    amp_en = use_bf16 and device.type == "cuda"
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        m = e - s
        if use_buckets and scratch is not None and device.type == "cuda":
            b = _pick_bucket(m, chunk_size)
            scratch.ensure(b)
            scratch.rel[:m].copy_(buf.rel_t[s:e].to(device, non_blocking=True))
            scratch.low[:m].copy_(buf.low_t[s:e].to(device, non_blocking=True))
            scratch.edges[:m].copy_(buf.edges_t[s:e].to(device, non_blocking=True))
            scratch.scalars[:m].copy_(buf.scalars_t[s:e], non_blocking=True)
            _cg_mark()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                vals = model(scratch.rel[:b], scratch.low[:b], scratch.edges[:b], scratch.scalars[:b])
            out[s:e] = vals[:m].float().cpu().numpy()
        else:
            rel = buf.rel_t[s:e].to(device, non_blocking=True).int()
            low = buf.low_t[s:e].to(device, non_blocking=True).int()
            edges = buf.edges_t[s:e].to(device, non_blocking=True).int()
            scalars = buf.scalars_t[s:e].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                vals = model(rel, low, edges, scalars)
            out[s:e] = vals.float().cpu().numpy()
    return out


@torch.no_grad()
def eval_host_buf_resident(
    model: torch.nn.Module,
    buf: FeatureHostBuf,
    n: int,
    device: torch.device,
    use_bf16: bool,
    chunk_size: int = 8192,
    scratch: GpuScratchBuf | None = None,
    use_buckets: bool = False,
) -> tuple[np.ndarray, GpuScratchBuf | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Upload uint8 features once to GPU, evaluate `model` with bucketed CUDA graphs, keep resident."""
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    amp_en = use_bf16 and device.type == "cuda"
    if use_buckets and scratch is not None and device.type == "cuda":
        cap_need = max(n, _pick_bucket(min(n, chunk_size), chunk_size))
        scratch.ensure(cap_need)
        scratch.rel[:n].copy_(buf.rel_t[:n].to(device, non_blocking=True))
        scratch.low[:n].copy_(buf.low_t[:n].to(device, non_blocking=True))
        scratch.edges[:n].copy_(buf.edges_t[:n].to(device, non_blocking=True))
        scratch.scalars[:n].copy_(buf.scalars_t[:n], non_blocking=True)
        if n <= chunk_size:
            b = _pick_bucket(n, chunk_size)
            scratch.ensure(b)
            _cg_mark()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                vals = model(scratch.rel[:b], scratch.low[:b], scratch.edges[:b], scratch.scalars[:b])
            out = vals[:n].float().cpu().numpy()
        else:
            out = np.empty(n, dtype=np.float32)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                m = e - s
                b = _pick_bucket(m, chunk_size)
                scratch.ensure(s + b)
                _cg_mark()
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                    vals = model(
                        scratch.rel[s : s + b],
                        scratch.low[s : s + b],
                        scratch.edges[s : s + b],
                        scratch.scalars[s : s + b],
                    )
                out[s:e] = vals[:m].float().cpu().numpy()
        return out, scratch

    rel_all = buf.rel_t[:n].to(device, non_blocking=True).int()
    low_all = buf.low_t[:n].to(device, non_blocking=True).int()
    edges_all = buf.edges_t[:n].to(device, non_blocking=True).int()
    scalars_all = buf.scalars_t[:n].to(device, non_blocking=True)
    if n <= chunk_size:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
            vals = model(rel_all, low_all, edges_all, scalars_all)
        out = vals.float().cpu().numpy()
    else:
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                vals = model(rel_all[s:e], low_all[s:e], edges_all[s:e], scalars_all[s:e])
            out[s:e] = vals.float().cpu().numpy()
    return out, (rel_all, low_all, edges_all, scalars_all)


@torch.no_grad()
def eval_resident_indexed(
    model: torch.nn.Module,
    gpu_feats: GpuScratchBuf | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    idx_gpu: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    chunk_size: int = 8192,
    win_scratch: GpuScratchBuf | None = None,
    use_buckets: bool = False,
) -> np.ndarray:
    """Evaluate `model` on VRAM-resident features indexed by `idx_gpu` (zero CPU extract, zero H2D!)."""
    n = int(idx_gpu.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    amp_en = use_bf16 and device.type == "cuda"
    if isinstance(gpu_feats, GpuScratchBuf):
        rel_all, low_all, edges_all, scalars_all = (
            gpu_feats.rel, gpu_feats.low, gpu_feats.edges, gpu_feats.scalars
        )
    else:
        rel_all, low_all, edges_all, scalars_all = gpu_feats

    if use_buckets and win_scratch is not None and device.type == "cuda":
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            m = e - s
            b = _pick_bucket(m, chunk_size)
            win_scratch.ensure(b)
            sub = idx_gpu[s:e]
            torch.index_select(rel_all, 0, sub, out=win_scratch.rel[:m])
            torch.index_select(low_all, 0, sub, out=win_scratch.low[:m])
            torch.index_select(edges_all, 0, sub, out=win_scratch.edges[:m])
            torch.index_select(scalars_all, 0, sub, out=win_scratch.scalars[:m])
            _cg_mark()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                vals = model(
                    win_scratch.rel[:b], win_scratch.low[:b], win_scratch.edges[:b], win_scratch.scalars[:b]
                )
            out[s:e] = vals[:m].float().cpu().numpy()
        return out

    if n <= chunk_size:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
            vals = model(rel_all[idx_gpu], low_all[idx_gpu], edges_all[idx_gpu], scalars_all[idx_gpu])
        return vals.float().cpu().numpy()
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        sub = idx_gpu[s:e]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
            vals = model(rel_all[sub], low_all[sub], edges_all[sub], scalars_all[sub])
        out[s:e] = vals.float().cpu().numpy()
    return out


def run_eval_pool(
    lib: ctypes.CDLL,
    model: torch.nn.Module,
    buf: FeatureHostBuf,
    device: torch.device,
    use_bf16: bool,
    num_games: int,
    mode: int,
    min_prob: float,
    base_seed: int,
    start_boards: np.ndarray | None = None,
    start_is_fr: np.ndarray | None = None,
    record_scout: bool = False,
    drain_to_env: ctypes.c_void_p | None = None,
    chunk_size: int = 8192,
    scratch: GpuScratchBuf | None = None,
    use_buckets: bool = False,
) -> dict:
    t0 = time.perf_counter()
    sb_ptr = (
        start_boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        if start_boards is not None
        else ctypes.POINTER(ctypes.c_uint64)()
    )
    fr_ptr = (
        start_is_fr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if start_is_fr is not None
        else ctypes.POINTER(ctypes.c_uint8)()
    )
    ep = lib.eval_pool_new(
        num_games, mode, float(min_prob), int(base_seed), sb_ptr, fr_ptr, 1 if record_scout else 0
    )
    try:
        while True:
            n_leaves = lib.eval_pool_expand(ep)
            if n_leaves == 0:
                break
            buf.ensure(n_leaves)
            lib.eval_pool_extract_leaves(ep, *buf.ptrs())
            vals = eval_host_buf(
                model, buf, n_leaves, device, use_bf16,
                chunk_size=chunk_size, scratch=scratch, use_buckets=use_buckets,
            )
            alive = lib.eval_pool_step(ep, vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            if alive == 0:
                break

        scores = np.empty(num_games, dtype=np.uint32)
        moves = np.empty(num_games, dtype=np.uint32)
        mtiles = np.empty(num_games, dtype=np.uint32)
        from_fr = np.empty(num_games, dtype=np.uint8)
        total_evals = ctypes.c_uint64(0)
        lib.eval_pool_summary(
            ep,
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            moves.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            mtiles.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            from_fr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(total_evals),
        )
        scout_stats = None
        if drain_to_env is not None:
            st = np.empty(3, dtype=np.uint64)
            lib.eval_pool_drain_to_env(
                ep, drain_to_env, st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            )
            scout_stats = (int(st[0]), int(st[1]), int(st[2]))
    finally:
        lib.eval_pool_free(ep)

    dt = time.perf_counter() - t0
    tot_mv = int(moves.sum())
    return {
        "games": num_games,
        "mean": float(scores.mean()),
        "median": float(np.median(scores)),
        "max": int(scores.max()),
        "mean_moves": float(moves.mean()),
        "r2k": float((mtiles >= 2048).mean()),
        "r4k": float((mtiles >= 4096).mean()),
        "r8k": float((mtiles >= 8192).mean()),
        "r16k": float((mtiles >= 16384).mean()),
        "r32k": float((mtiles >= 32768).mean()),
        "wall_secs": dt,
        "ms_per_mv": (dt * 1000.0 / max(tot_mv, 1)),
        "evals_per_mv": (float(total_evals.value) / max(tot_mv, 1)),
        "scout_stats": scout_stats,
    }


def print_eval(label: str, res: dict) -> None:
    print(
        f"{label:22s} | mean {res['mean']:8.0f} | med {res['median']:8.0f} | max {res['max']:7d} | "
        f"2k {res['r2k']*100:5.1f}% | 4k {res['r4k']*100:5.1f}% | 8k {res['r8k']*100:5.1f}% | "
        f"16k {res['r16k']*100:5.1f}% | 32k {res['r32k']*100:4.1f}% | "
        f"{res['wall_secs']:.2f}s ({res['ms_per_mv']:.3f} ms/mv)",
        flush=True,
    )


# ---- D4 Symmetry Invariance & Speed Self-Test ----

def d4_transform_board(board_u64: int, sym: int) -> int:
    ranks = [(board_u64 >> (4 * i)) & 0xF for i in range(16)]
    out = 0
    for r in range(4):
        for c in range(4):
            rr, cc = r, c
            if sym & 4:
                rr, cc = cc, rr
            rot = sym & 3
            for _ in range(rot):
                rr, cc = cc, 3 - rr
            v = ranks[r * 4 + c]
            out |= v << (4 * (rr * 4 + cc))
    return out


def run_self_test(
    lib: ctypes.CDLL,
    device: torch.device,
    d_model: int,
    n_heads: int,
    n_layers: int,
    use_bf16: bool,
    use_compile: bool,
    num_bins: int = 0,
) -> None:
    torch.manual_seed(42)
    model = RelNetV3Pure(d_model=d_model, n_heads=n_heads, n_layers=n_layers, num_bins=num_bins).to(device)
    # Put non-zero weights on readout heads so output isn't trivially 0!
    with torch.no_grad():
        model.fine.weight.uniform_(-0.2, 0.2)
        model.cell2.weight.uniform_(-0.2, 0.2)
    model.eval()

    rng = np.random.default_rng(123)
    boards = []
    for _ in range(32):
        b = 0
        for i in range(16):
            r = 0 if rng.random() < 0.25 else int(rng.integers(1, 15))
            b |= r << (4 * i)
        boards.append(b)

    all_sym = np.array([d4_transform_board(b, s) for b in boards for s in range(8)], dtype=np.uint64)
    buf = FeatureHostBuf(len(all_sym))
    lib.extract_features_batch(
        all_sym.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        len(all_sym),
        *buf.ptrs(),
    )
    # Test strict IEEE FP32 D4 invariance first (disable TF32 during exact symmetry check!)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    vals = eval_host_buf(model, buf, len(all_sym), device, use_bf16=False).reshape(32, 8)
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    max_diff = float(np.max(np.abs(vals - vals[:, :1])))
    rel_diff = max_diff / max(float(np.max(np.abs(vals))), 1.0)
    print(
        f"[SelfTest] D4 8-symmetry invariance max_diff (strict fp32, bins={num_bins}) = {max_diff:.6f} "
        f"(rel={rel_diff:.2e}, param_count={model.param_count():,})"
    )
    assert rel_diff < 1e-4, f"D4 invariance failed: max_diff={max_diff}, rel={rel_diff}"

    # Verify gradients are non-zero and finite
    model.train()
    rel = buf.rel_t[:64].to(device).int()
    low = buf.low_t[:64].to(device).int()
    edges = buf.edges_t[:64].to(device).int()
    scalars = buf.scalars_t[:64].to(device)
    head_out = model.forward_head(rel, low, edges, scalars)
    if num_bins > 0:
        loss = model.hl_gauss_loss(head_out, torch.full((64,), 25000.0, device=device))
    else:
        loss = unclipped_huber_loss(head_out, torch.full((64,), 25000.0, device=device))
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
    print(f"[SelfTest] Backward grad check (bins={num_bins}): loss={loss.item():.4f}, grad_norm={gnorm:.4f}")
    assert math.isfinite(gnorm) and gnorm > 0.0

    # Benchmark forward throughput on RTX 4090
    if use_compile:
        eval_m = torch.compile(model, dynamic=True)
    else:
        eval_m = model
    eval_m.eval()
    n_bench = 4096
    bench_boards = np.array([boards[i % 32] for i in range(n_bench)], dtype=np.uint64)
    buf.ensure(n_bench)
    lib.extract_features_batch(
        bench_boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        n_bench,
        *buf.ptrs(),
    )
    # Warmup
    for _ in range(5):
        _ = eval_host_buf(eval_m, buf, n_bench, device, use_bf16=use_bf16, chunk_size=4096)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        _ = eval_host_buf(eval_m, buf, n_bench, device, use_bf16=use_bf16, chunk_size=4096)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    bps = (n_bench * iters) / dt
    print(
        f"[SelfTest] GPU Throughput (d={d_model}, L={n_layers}, bf16={use_bf16}, compile={use_compile}): "
        f"{bps/1e3:.1f}k boards/sec ({dt*1000/iters:.2f} ms per {n_bench} boards)"
    )


def save_ckpt(path: Path, model: RelNetV3Pure, target: RelNetV3Pure, meta: dict, opt: torch.optim.Optimizer | None = None) -> None:
    tmp = path.with_suffix(".tmp")
    payload = {
        "d_model": model.d_model,
        "n_heads": model.n_heads,
        "n_layers": model.n_layers,
        "num_bins": model.num_bins,
        "hl_z_max": model.hl_z_max,
        "hl_sigma_ratio": model.hl_sigma_ratio,
        "model": model.state_dict(),
        "target": target.state_dict(),
        "meta": meta,
    }
    if opt is not None:
        payload["opt"] = opt.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_ckpt(path: Path, device: torch.device) -> tuple[RelNetV3Pure, RelNetV3Pure, dict, dict | None]:
    data = torch.load(path, map_location=device, weights_only=False)
    num_bins = int(data.get("num_bins", 0))
    hl_z_max = float(data.get("hl_z_max", 20.0))
    hl_sigma_ratio = float(data.get("hl_sigma_ratio", 0.75))
    model = RelNetV3Pure(
        d_model=data["d_model"],
        n_heads=data["n_heads"],
        n_layers=data["n_layers"],
        num_bins=num_bins,
        hl_z_max=hl_z_max,
        hl_sigma_ratio=hl_sigma_ratio,
    ).to(device)
    target = RelNetV3Pure(
        d_model=data["d_model"],
        n_heads=data["n_heads"],
        n_layers=data["n_layers"],
        num_bins=num_bins,
        hl_z_max=hl_z_max,
        hl_sigma_ratio=hl_sigma_ratio,
    ).to(device)
    model.load_state_dict(data["model"])
    target.load_state_dict(data["target"])
    return model, target, data.get("meta", {}), data.get("opt", None)


def train(args: argparse.Namespace) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lib = load_fast2048(args.lib)

    if args.self_test:
        run_self_test(
            lib, device, args.d_model, args.n_heads, args.layers, args.bf16, args.compile, num_bins=args.num_bins
        )
        return

    if args.eval_only:
        model, target, meta, _ = load_ckpt(Path(args.eval_only), device)
        eval_net = target if not args.use_online_net else model
        eval_net.eval()
        use_cg = bool(args.compile and device.type == "cuda")
        if use_cg:
            eval_net = torch.compile(eval_net, mode="reduce-overhead")
        elif args.compile:
            eval_net = torch.compile(eval_net, dynamic=True)
        print(
            f"Loaded {args.eval_only} (d={model.d_model}, h={model.n_heads}, L={model.n_layers}, "
            f"bins={model.num_bins}, {model.param_count():,} params) on {device} | meta={meta}",
            flush=True,
        )
        buf = FeatureHostBuf(16384)
        e_scratch = GpuScratchBuf(args.chunk_size, device) if use_cg else None
        if args.eval_1ply > 0:
            r1 = run_eval_pool(lib, eval_net, buf, device, args.bf16, args.eval_1ply, 1, 0.0, args.eval_seed, chunk_size=args.chunk_size, scratch=e_scratch, use_buckets=use_cg)
            print_eval("1-ply", r1)
        if args.eval_2ply > 0:
            r2 = run_eval_pool(lib, eval_net, buf, device, args.bf16, args.eval_2ply, 2, 0.0, args.eval_seed + 10_000_000, chunk_size=args.chunk_size, scratch=e_scratch, use_buckets=use_cg)
            print_eval("2-ply", r2)
        if args.eval_3ply > 0:
            r3 = run_eval_pool(lib, eval_net, buf, device, args.bf16, args.eval_3ply, 3, args.min_prob, args.eval_seed + 20_000_000, chunk_size=args.chunk_size, scratch=e_scratch, use_buckets=use_cg)
            print_eval(f"3-ply p={args.min_prob:.0e}", r3)
        if args.eval_4ply > 0:
            r4 = run_eval_pool(lib, eval_net, buf, device, args.bf16, args.eval_4ply, 4, args.min_prob_4ply, args.eval_seed + 30_000_000, chunk_size=args.chunk_size, scratch=e_scratch, use_buckets=use_cg)
            print_eval(f"4-ply p={args.min_prob_4ply:.0e}", r4)
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    opt_state = None
    if args.resume:
        model, target_net, meta, opt_state = load_ckpt(Path(args.resume), device)
        print(f"Resumed weights from {args.resume} (meta={meta}, has_opt={opt_state is not None})", flush=True)
    else:
        model = RelNetV3Pure(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.layers,
            num_bins=args.num_bins,
            hl_z_max=args.hl_z_max,
            hl_sigma_ratio=args.hl_sigma_ratio,
        ).to(device)
        target_net = copy.deepcopy(model).to(device)
    target_net.eval()
    eval_ema_net = copy.deepcopy(target_net).to(device)
    eval_ema_net.eval()

    use_cg = bool(args.compile and device.type == "cuda")
    if use_cg:
        # Bucketed CUDA Graphs (mode="reduce-overhead") eliminate CPU kernel-launch bottleneck!
        infer_model = torch.compile(model, mode="reduce-overhead")
        train_bwd_fn = torch.compile(model.forward_head, mode="reduce-overhead")
        eval_target = torch.compile(target_net, mode="reduce-overhead")
        eval_polyak = torch.compile(eval_ema_net, mode="reduce-overhead")
    elif args.compile:
        infer_model = torch.compile(model, dynamic=True)
        train_bwd_fn = torch.compile(model.forward_head)
        eval_target = torch.compile(target_net, dynamic=True)
        eval_polyak = torch.compile(eval_ema_net, dynamic=True)
    else:
        infer_model = model
        train_bwd_fn = model.forward_head
        eval_target = target_net
        eval_polyak = eval_ema_net

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == "cuda"))
    if opt_state is not None:
        opt.load_state_dict(opt_state)

    ema_tau_min = args.ema_tau_min if args.ema_tau_min > 0.0 else args.ema_tau
    tag = f"v4.2-Ceiling(HL-{model.num_bins})" if model.num_bins > 0 else "v4.1-FastFloor"
    print(
        f"=== CUDA RelNet {tag} Exact-TD | d={model.d_model} h={model.n_heads} L={model.n_layers} "
        f"({model.param_count():,} params) | device={device} bf16={args.bf16} compile={args.compile} | "
        f"gamma={args.gamma} tau={args.ema_tau}..{ema_tau_min} eval_tau={args.eval_tau} frontier={args.frontier_frac} | "
        f"crunch_e={args.crunch_empty} auto3ply={args.scout_auto_3ply:.0f} | "
        f"envs={args.num_envs} bs={args.batch_size} upd/step={args.updates_per_step} "
        f"lr={args.lr}..{args.lr_min} ===",
        flush=True,
    )

    metrics_path = out_dir / "metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "moves", "updates", "train_secs", "loss", "mean_v", "frontier_top", "ply",
                "games", "mean", "median", "max", "r2k", "r4k", "r8k", "r16k", "r32k", "ms_per_mv",
            ]
        )

    env_pool = lib.env_pool_new(
        args.num_envs,
        args.replay_cap,
        args.term_cap,
        args.high_cap,
        float(args.frontier_frac),
        int(args.seed),
    )
    exact_ctx = lib.exact_ctx_new()
    crunch_ctx = lib.crunch_ctx_new() if args.crunch_empty > 0 else None
    buf = FeatureHostBuf(16384)
    batch_buf = FeatureHostBuf(max(args.batch_size, 256))
    u_scratch = GpuScratchBuf(args.chunk_size, device) if use_cg else None
    w_scratch = GpuScratchBuf(args.chunk_size, device) if use_cg else None
    b_scratch = GpuScratchBuf(args.batch_size, device) if use_cg else None
    b_targets_gpu = torch.zeros(args.batch_size, dtype=torch.float32, device=device)
    win_uids_t = torch.empty(16384, dtype=torch.int32, pin_memory=(device.type == "cuda"))
    win_uids_np = win_uids_t.numpy()
    b_afters_np = np.empty(args.batch_size, dtype=np.uint64)
    b_targets_np = np.empty(args.batch_size, dtype=np.float32)
    info_np = np.empty(6, dtype=np.uint64)
    extra_np = np.empty(2, dtype=np.uint64)
    scout_starts_np = np.empty(max(args.scout_games, 1), dtype=np.uint64)
    scout_fr_np = np.empty(max(args.scout_games, 1), dtype=np.uint8)

    warmup_min = max(args.batch_size * 16, 4096)
    train_secs = 0.0
    total_updates = 0
    next_eval_secs = args.eval_every_secs
    next_scout_secs = 0.0 if (args.resume and args.scout_games > 0) else args.scout_every_secs
    if args.scout_games <= 0:
        next_scout_secs = float("inf")

    best_1ply = -1.0
    best_2ply = -1.0
    best_3ply = -1.0
    last_loss = 0.0
    last_mean_v = 0.0
    scout_seed = args.seed + 777_000
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float32
    amp_en = args.bf16 and device.type == "cuda"

    try:
        while True:
            step_t0 = time.perf_counter()

            # 1. Batched 1-ply environment collection
            n_cands = lib.env_pool_propose(env_pool)
            if n_cands > 0:
                buf.ensure(n_cands)
                lib.env_pool_extract_cands(env_pool, *buf.ptrs())
                cvals = eval_host_buf(
                    infer_model, buf, n_cands, device, args.bf16,
                    chunk_size=args.chunk_size, scratch=u_scratch, use_buckets=use_cg,
                )
                lib.env_pool_step(
                    env_pool,
                    cvals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    float(args.gamma),
                    float(args.epsilon),
                )

            lib.env_pool_info(env_pool, info_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
            replay_len = int(info_np[0])

            # 2. Exact 1-Step Expectimax TD updates (5-Pool Stratified Replay + Dynamic tau + CUDA Graphs)
            if replay_len >= warmup_min:
                prog = min(max(train_secs / args.max_secs, 0.0), 1.0)
                cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
                lr = args.lr_min + (args.lr - args.lr_min) * cos_w
                cur_tau = ema_tau_min + (args.ema_tau - ema_tau_min) * cos_w
                for pg in opt.param_groups:
                    pg["lr"] = lr

                for _ in range(args.updates_per_step):
                    got = lib.env_pool_sample_batch(
                        env_pool,
                        args.batch_size,
                        b_afters_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    )
                    if got < args.batch_size:
                        break

                    n_uniq = lib.exact_ctx_expand(
                        exact_ctx,
                        b_afters_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        args.batch_size,
                    )
                    if n_uniq > 0:
                        buf.ensure(n_uniq)
                        lib.exact_ctx_extract_unique(exact_ctx, *buf.ptrs())
                        u_vals_m, gpu_feats = eval_host_buf_resident(
                            infer_model, buf, n_uniq, device, args.bf16,
                            chunk_size=args.chunk_size, scratch=u_scratch, use_buckets=use_cg,
                        )
                        n_win = lib.exact_ctx_select_winners(
                            exact_ctx,
                            u_vals_m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            float(args.gamma),
                        )
                        if n_win > 0:
                            if n_win > win_uids_t.shape[0]:
                                win_uids_t = torch.empty(
                                    max(n_win, win_uids_t.shape[0] * 2),
                                    dtype=torch.int32,
                                    pin_memory=(device.type == "cuda"),
                                )
                                win_uids_np = win_uids_t.numpy()
                            lib.exact_ctx_copy_win_uids(
                                exact_ctx, win_uids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                            )
                            w_idx = win_uids_t[:n_win].to(device, non_blocking=True).long()
                            w_vals_t = eval_resident_indexed(
                                eval_target, gpu_feats, w_idx, device, args.bf16,
                                chunk_size=args.chunk_size, win_scratch=w_scratch, use_buckets=use_cg,
                            )
                            lib.exact_ctx_reduce(
                                exact_ctx,
                                w_vals_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                float(args.gamma),
                                b_targets_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                        else:
                            b_targets_np.fill(0.0)
                        del gpu_feats
                    else:
                        b_targets_np.fill(0.0)

                    # Optional Crunch-Only Exact 2-Step Expectimax Target (empty <= crunch_empty)
                    if crunch_ctx is not None and total_updates >= 512:
                        n_crunch = lib.crunch_ctx_expand(
                            crunch_ctx,
                            b_afters_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                            args.batch_size,
                            int(args.crunch_empty),
                            float(args.crunch_min_prob),
                        )
                        if n_crunch > 0:
                            buf.ensure(n_crunch)
                            lib.crunch_ctx_extract_unique(crunch_ctx, *buf.ptrs())
                            c_vals_t = eval_host_buf(
                                eval_target, buf, n_crunch, device, args.bf16,
                                chunk_size=args.chunk_size, scratch=w_scratch, use_buckets=use_cg,
                            )
                            lib.crunch_ctx_reduce(
                                crunch_ctx,
                                c_vals_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                float(args.gamma),
                                b_targets_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )

                    # Extract batch afterstates & run CUDA-Graph backward pass
                    lib.extract_features_batch(
                        b_afters_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        args.batch_size,
                        *batch_buf.ptrs(),
                    )
                    if use_cg and b_scratch is not None:
                        b_scratch.rel.copy_(batch_buf.rel_t[: args.batch_size].to(device, non_blocking=True))
                        b_scratch.low.copy_(batch_buf.low_t[: args.batch_size].to(device, non_blocking=True))
                        b_scratch.edges.copy_(batch_buf.edges_t[: args.batch_size].to(device, non_blocking=True))
                        b_scratch.scalars.copy_(batch_buf.scalars_t[: args.batch_size], non_blocking=True)
                        b_targets_gpu.copy_(torch.from_numpy(b_targets_np), non_blocking=True)
                        rel, low, edges, scalars = (
                            b_scratch.rel, b_scratch.low, b_scratch.edges, b_scratch.scalars
                        )
                        targets = b_targets_gpu
                    else:
                        rel = batch_buf.rel_t[: args.batch_size].to(device, non_blocking=True).int()
                        low = batch_buf.low_t[: args.batch_size].to(device, non_blocking=True).int()
                        edges = batch_buf.edges_t[: args.batch_size].to(device, non_blocking=True).int()
                        scalars = batch_buf.scalars_t[: args.batch_size].to(device, non_blocking=True)
                        targets = torch.from_numpy(b_targets_np).to(device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    _cg_mark()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_en):
                        head_out = train_bwd_fn(rel, low, edges, scalars)
                        if model.num_bins > 0:
                            loss = model.hl_gauss_loss(head_out, targets)
                            pred_pts = model.logits_to_pts(head_out.detach())
                        else:
                            loss = unclipped_huber_loss(head_out, targets, delta=50.0)
                            pred_pts = head_out.detach() * SCALAR_SCALE
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    ema_update_(target_net, model, cur_tau)
                    total_updates += 1
                    # Ultra-smooth Polyak evaluation average (ramps smoothly early, locks to eval_tau)
                    e_tau = max(args.eval_tau, 1.0 / (total_updates * 0.05 + 10.0))
                    ema_update_(eval_ema_net, model, e_tau)
                    last_loss = float(loss.item())
                    last_mean_v = float(pred_pts.mean().item())

                    # Lightweight TD-error hard-example mining (optional; disabled via --no-hard-replay)
                    if (not args.no_hard_replay) and total_updates >= 256 and (total_updates & 1) == 0:
                        abs_err = (pred_pts - targets).abs()
                        thr = abs_err.mean() * 2.0
                        k_hard = max(args.batch_size // 8, 8)
                        top_vals, top_idx = torch.topk(abs_err, k_hard)
                        mask = top_vals > thr
                        if mask.any():
                            sel = top_idx[mask].cpu().numpy()
                            hard_boards = np.ascontiguousarray(b_afters_np[sel], dtype=np.uint64)
                            lib.env_pool_push_hard(
                                env_pool,
                                hard_boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                len(hard_boards),
                            )

            train_secs += time.perf_counter() - step_t0

            # 3. Lockstep GPU 2-Ply / Auto-3-Ply Frontier Scout burst (blazing fast on RTX 4090!)
            if train_secs >= next_scout_secs and train_secs < args.max_secs:
                st0 = time.perf_counter()
                cur_scout_ply = args.scout_ply
                cur_scout_games = args.scout_games
                cur_scout_minp = args.min_prob
                if args.scout_auto_3ply > 0.0 and best_2ply >= args.scout_auto_3ply and cur_scout_ply < 3:
                    cur_scout_ply = 3
                    cur_scout_games = max(min(args.scout_games // 2, 16), 8)
                    cur_scout_minp = max(args.min_prob, 0.008)
                lib.env_pool_sample_scout_starts(
                    env_pool,
                    cur_scout_games,
                    scout_starts_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    scout_fr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
                scout_seed += cur_scout_games + 17
                s_res = run_eval_pool(
                    lib,
                    eval_polyak,
                    buf,
                    device,
                    args.bf16,
                    cur_scout_games,
                    mode=cur_scout_ply,
                    min_prob=cur_scout_minp,
                    base_seed=scout_seed,
                    start_boards=scout_starts_np[:cur_scout_games],
                    start_is_fr=scout_fr_np[:cur_scout_games],
                    record_scout=True,
                    drain_to_env=env_pool,
                    chunk_size=args.chunk_size,
                    scratch=u_scratch,
                    use_buckets=use_cg,
                )
                sdt = time.perf_counter() - st0
                train_secs += sdt
                lib.env_pool_info(env_pool, info_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
                lib.env_pool_extra_info(env_pool, extra_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
                s_mv, s_fr, s_fresh = s_res["scout_stats"]
                print(
                    f"   [{cur_scout_ply}-ply scout @ {train_secs:.0f}s] {cur_scout_games} games "
                    f"({s_mv//1000}k mv, {s_fr} fr adds) in {sdt:.1f}s | fresh={s_fresh} | "
                    f"frontier_top={int(info_np[3])} | pools=({int(info_np[0])//1000}k/{int(info_np[1])//1000}k/{int(info_np[2])//1000}k/d{int(extra_np[0])//1000}k/h{int(extra_np[1])//1000}k)",
                    flush=True,
                )
                while next_scout_secs <= train_secs:
                    next_scout_secs += args.scout_every_secs

            done = train_secs >= args.max_secs
            if train_secs >= next_eval_secs or done:
                lib.env_pool_info(env_pool, info_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
                tot_moves = int(info_np[4])
                tot_eps = int(info_np[5])
                top_thr = int(info_np[3])
                cur_lr = opt.param_groups[0]["lr"]

                r1 = run_eval_pool(
                    lib, eval_polyak, buf, device, args.bf16, args.eval_1ply, 1, 0.0, 400_000_000,
                    chunk_size=args.chunk_size, scratch=u_scratch, use_buckets=use_cg,
                )
                print_eval(f"t={train_secs:4.0f}s u={total_updates} V={last_mean_v:.0f}", r1)
                print(
                    f"   ep={tot_eps} moves={tot_moves//1000}k loss={last_loss:.4f} lr={cur_lr:.5f} "
                    f"frontier_top={top_thr} ({tot_moves/max(train_secs,1)*60/1e3:.0f}k mv/m, {total_updates/max(train_secs,1):.1f} upd/s)",
                    flush=True,
                )

                rows = [(1, r1)]
                meta = {
                    "train_secs": train_secs,
                    "updates": total_updates,
                    "moves": tot_moves,
                    "mean_1ply": r1["mean"],
                    "frontier_top": top_thr,
                }
                if r1["mean"] > best_1ply:
                    best_1ply = r1["mean"]
                    save_ckpt(out_dir / "best.pt", model, eval_ema_net, meta, opt)

                if args.eval_2ply > 0:
                    r2 = run_eval_pool(
                        lib, eval_polyak, buf, device, args.bf16, args.eval_2ply, 2, 0.0, 410_000_000,
                        chunk_size=args.chunk_size, scratch=u_scratch, use_buckets=use_cg,
                    )
                    print_eval(f"  -> 2-ply ({train_secs:.0f}s)", r2)
                    rows.append((2, r2))
                    meta["mean_2ply"] = r2["mean"]
                    if r2["mean"] > best_2ply:
                        best_2ply = r2["mean"]
                        save_ckpt(out_dir / "best_2ply.pt", model, eval_ema_net, meta, opt)

                if args.eval_3ply > 0 and (done or (int(train_secs // args.eval_every_secs) % args.eval_3ply_every == 0)):
                    r3 = run_eval_pool(
                        lib, eval_polyak, buf, device, args.bf16, args.eval_3ply, 3, args.min_prob, 420_000_000,
                        chunk_size=args.chunk_size, scratch=u_scratch, use_buckets=use_cg,
                    )
                    print_eval(f"  -> 3-ply ({train_secs:.0f}s)", r3)
                    rows.append((3, r3))
                    meta["mean_3ply"] = r3["mean"]
                    meta["r16k_3ply"] = r3["r16k"]
                    if r3["mean"] > best_3ply:
                        best_3ply = r3["mean"]
                        save_ckpt(out_dir / "best_3ply.pt", model, eval_ema_net, meta, opt)

                save_ckpt(out_dir / "latest.pt", model, eval_ema_net, meta, opt)
                with open(metrics_path, "a", newline="") as f:
                    w = csv.writer(f)
                    for ply, r in rows:
                        w.writerow(
                            [
                                tot_moves, total_updates, f"{train_secs:.2f}", f"{last_loss:.5f}",
                                f"{last_mean_v:.1f}", top_thr, ply, r["games"], f"{r['mean']:.2f}",
                                f"{r['median']:.2f}", r["max"], f"{r['r2k']:.4f}", f"{r['r4k']:.4f}",
                                f"{r['r8k']:.4f}", f"{r['r16k']:.4f}", f"{r['r32k']:.4f}", f"{r['ms_per_mv']:.3f}",
                            ]
                        )

                while next_eval_secs <= train_secs:
                    next_eval_secs += args.eval_every_secs

            if done:
                break
    finally:
        if crunch_ctx is not None:
            lib.crunch_ctx_free(crunch_ctx)
        lib.exact_ctx_free(exact_ctx)
        lib.env_pool_free(env_pool)

    print(f"Finished CUDA RelNet v3-Pure TD: {total_updates} updates in {train_secs:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--lib", type=str, default=None)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--eval-only", type=str, default=None)
    p.add_argument("--use-online-net", action="store_true")
    p.add_argument("--eval-seed", type=int, default=600_000_000)

    p.add_argument("--out", type=str, default="runs_gpu/relnet-d96L4")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--num-bins", type=int, default=0)
    p.add_argument("--hl-z-max", type=float, default=20.0)
    p.add_argument("--hl-sigma-ratio", type=float, default=0.75)
    p.add_argument("--crunch-empty", type=int, default=0)
    p.add_argument("--crunch-min-prob", type=float, default=0.025)
    p.add_argument("--no-hard-replay", action="store_true", default=False)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--chunk-size", type=int, default=4096)

    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr-min", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--ema-tau", type=float, default=0.04)
    p.add_argument("--ema-tau-min", type=float, default=0.008)
    p.add_argument("--eval-tau", type=float, default=0.001)
    p.add_argument("--epsilon", type=float, default=0.0)
    p.add_argument("--frontier-frac", type=float, default=0.60)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--replay-cap", type=int, default=500_000)
    p.add_argument("--term-cap", type=int, default=100_000)
    p.add_argument("--high-cap", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--updates-per-step", type=int, default=2)

    p.add_argument("--scout-games", type=int, default=64)
    p.add_argument("--scout-ply", type=int, default=2)
    p.add_argument("--scout-every-secs", type=float, default=90.0)
    p.add_argument("--scout-auto-3ply", type=float, default=0.0)

    p.add_argument("--max-secs", type=float, default=1800.0)
    p.add_argument("--eval-every-secs", type=float, default=180.0)
    p.add_argument("--eval-1ply", type=int, default=64)
    p.add_argument("--eval-2ply", type=int, default=32)
    p.add_argument("--eval-3ply", type=int, default=16)
    p.add_argument("--eval-3ply-every", type=int, default=2)
    p.add_argument("--eval-4ply", type=int, default=0)
    p.add_argument("--min-prob", type=float, default=0.005)
    p.add_argument("--min-prob-4ply", type=float, default=0.006)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
