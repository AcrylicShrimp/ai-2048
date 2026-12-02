"""Pure-DL D4-Equivariant Rank-Shift-Invariant Relational Transformer (RelNet v3-Pure) on CUDA."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_REL_TOK = 16
NUM_LOW_TOK = 4
NUM_POS_ROLE = 3
NUM_EDGE_TOK = 100
SCALAR_SCALE = 1000.0

# 0 = corner, 1 = edge, 2 = center (strictly D4-invariant cell roles)
POS_ROLE_LIST = [
    0, 1, 1, 0,
    1, 2, 2, 1,
    1, 2, 2, 1,
    0, 1, 1, 0,
]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in fp32 for exact numerical stability under bf16 autocast
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight


class RelTransformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.inv_sqrt_hd = 1.0 / math.sqrt(self.hd)

        s_emb = 0.5 / math.sqrt(d_model)
        s_d = 1.0 / math.sqrt(d_model)
        s_2d = 1.0 / math.sqrt(2 * d_model)
        res_scale = 1.0 / math.sqrt(2 * n_layers)

        self.norm1 = RMSNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model)
        self.b_edge = nn.Parameter(torch.empty(NUM_EDGE_TOK, n_heads).uniform_(-0.1, 0.1))
        self.u_edge = nn.Parameter(
            torch.empty(NUM_EDGE_TOK, n_heads, self.hd).uniform_(-s_emb * 0.5, s_emb * 0.5)
        )
        self.w_o = nn.Linear(d_model, d_model)

        self.norm2 = RMSNorm(d_model)
        self.w_f1 = nn.Linear(d_model, 2 * d_model)
        self.w_f2 = nn.Linear(2 * d_model, d_model)

        # Match RelNet v3 residual-scaled initialization
        nn.init.uniform_(self.w_qkv.weight, -s_d, s_d)
        nn.init.zeros_(self.w_qkv.bias)
        nn.init.uniform_(self.w_o.weight, -s_d * res_scale, s_d * res_scale)
        nn.init.zeros_(self.w_o.bias)
        nn.init.uniform_(self.w_f1.weight, -s_d, s_d)
        nn.init.zeros_(self.w_f1.bias)
        nn.init.uniform_(self.w_f2.weight, -s_2d * res_scale, s_2d * res_scale)
        nn.init.zeros_(self.w_f2.bias)

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        # x: [B, 16, D], edges: [B, 16, 16] (long)
        bs = x.shape[0]
        h = self.n_heads
        hd = self.hd

        n1 = self.norm1(x)
        qkv = self.w_qkv(n1).view(bs, 16, 3, h, hd)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, 16, Hd]
        k = qkv[:, :, 1].transpose(1, 2)  # [B, H, 16, Hd]
        v = qkv[:, :, 2].transpose(1, 2)  # [B, H, 16, Hd]

        # Scores: [B, H, 16, 16] + relational edge bias [B, 16, 16, H] -> [B, H, 16, 16]
        edge_bias = F.embedding(edges, self.b_edge).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_hd + edge_bias
        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)

        # Standard value aggregation: [B, H, 16, Hd] -> [B, 16, H, Hd]
        out_v = torch.matmul(probs, v).transpose(1, 2)

        # Relational edge value aggregation: sum_j probs[b,h,i,j] * u_edge[edges[b,i,j], h, :]
        # Flatten u_edge to [100, D] for fast F.embedding, then reshape [B, 16, 16, H, Hd]
        u = F.embedding(edges, self.u_edge.view(NUM_EDGE_TOK, self.d_model)).view(
            bs, 16, 16, h, hd
        )
        out_u = torch.einsum("bhij,bijhd->bihd", probs, u)

        attn_out = (out_v + out_u).reshape(bs, 16, self.d_model)
        x = x + self.w_o(attn_out)

        n2 = self.norm2(x)
        x = x + self.w_f2(F.silu(self.w_f1(n2)))
        return x


class RelNetV3Pure(nn.Module):
    """Exact PyTorch CUDA mirror of RelNet v3-Pure (zero e_abs, DeepSets + Role-Stratified Pool).

    Supports both scalar regression head (`num_bins=0`, legacy v4/v4.1) and
    Jensen-corrected sqrt-space HL-Gauss distributional head (`num_bins=64`, v4.2-Ceiling).
    """

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 6,
        n_layers: int = 4,
        num_bins: int = 0,
        hl_z_max: float = 20.0,
        hl_sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_bins = int(num_bins)
        self.hl_z_max = float(hl_z_max)
        self.hl_sigma_ratio = float(hl_sigma_ratio)

        s_emb = 0.5 / math.sqrt(d_model)
        s_d = 1.0 / math.sqrt(d_model)
        read_in = 4 * d_model + 3
        s_r = 1.0 / math.sqrt(read_in)

        self.e_rel = nn.Parameter(torch.empty(NUM_REL_TOK, d_model).uniform_(-s_emb, s_emb))
        self.e_low = nn.Parameter(torch.empty(NUM_LOW_TOK, d_model).uniform_(-s_emb, s_emb))
        self.e_pos = nn.Parameter(torch.empty(NUM_POS_ROLE, d_model).uniform_(-s_emb, s_emb))

        self.register_buffer("pos_role", torch.tensor(POS_ROLE_LIST, dtype=torch.long), persistent=False)
        # Role-pooling weight matrix [3, 16]: corner=0.25, edge=0.125, center=0.25
        role_mat = torch.zeros(3, 16, dtype=torch.float32)
        for i, r in enumerate(POS_ROLE_LIST):
            role_mat[r, i] = 0.125 if r == 1 else 0.25
        self.register_buffer("role_mat", role_mat, persistent=False)

        self.layers = nn.ModuleList(
            [RelTransformerLayer(d_model, n_heads, n_layers) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)

        out_dim = self.num_bins if self.num_bins > 0 else 1

        # DeepSets per-cell additive value head (strictly D4-invariant sum over 16 cells)
        self.cell1 = nn.Linear(d_model, d_model)
        self.cell2 = nn.Linear(d_model, out_dim, bias=False)
        nn.init.uniform_(self.cell1.weight, -s_d, s_d)
        nn.init.zeros_(self.cell1.bias)
        nn.init.zeros_(self.cell2.weight)

        # Global role-stratified value MLP head
        self.h1 = nn.Linear(read_in, 2 * d_model)
        self.fine = nn.Linear(2 * d_model, out_dim)
        nn.init.uniform_(self.h1.weight, -s_r, s_r)
        nn.init.zeros_(self.h1.bias)
        nn.init.zeros_(self.fine.weight)
        nn.init.zeros_(self.fine.bias)

        if self.num_bins > 0:
            dz = self.hl_z_max / max(self.num_bins - 1, 1)
            sigma = self.hl_sigma_ratio * dz
            centers = torch.linspace(0.0, self.hl_z_max, self.num_bins, dtype=torch.float32)
            edges = torch.linspace(
                -0.5 * dz, self.hl_z_max + 0.5 * dz, self.num_bins + 1, dtype=torch.float32
            )
            # Exact Jensen-unbiased support values: E[(z+1)^2 - 1 - (sigma^2 + dz^2/12)] == y/1000
            var_eff = sigma * sigma + (dz * dz) / 12.0
            bin_vals = (SCALAR_SCALE * ((centers + 1.0).pow(2) - 1.0 - var_eff)).clamp(min=0.0)
            self.hl_sigma = float(sigma)
            self.register_buffer("bin_edges_z", edges, persistent=False)
            self.register_buffer("bin_values_pts", bin_vals, persistent=False)
            # Initialize logits near bin 0 (V ~ 250 pts) to prevent uniform-prior overestimation at t=0
            with torch.no_grad():
                init_logits = -0.5 * (centers / max(sigma, 1e-4)).pow(2)
                self.fine.bias.copy_(init_logits.clamp(min=-8.0))
        else:
            self.hl_sigma = 0.0

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_head(
        self,
        rel_tok: torch.Tensor,
        low_tok: torch.Tensor,
        edges: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `[B]` (scalar mode, 1k-pt units) or `[B, num_bins]` logits (HL-Gauss mode)."""
        x = (
            F.embedding(rel_tok, self.e_rel)
            + F.embedding(low_tok, self.e_low)
            + F.embedding(self.pos_role, self.e_pos).unsqueeze(0)
        )
        for layer in self.layers:
            x = layer(x, edges)
        z = self.norm_f(x)  # [B, 16, D]

        # Role-stratified mean pooling [B, 3, D] + global max [B, D] + 3 scalars
        role_means = torch.einsum("ri,bid->brd", self.role_mat.to(z.dtype), z).reshape(
            z.shape[0], 3 * self.d_model
        )
        g_max = z.amax(dim=1)  # [B, D]
        pooled = torch.cat([role_means, g_max, scalars.to(z.dtype)], dim=-1)  # [B, 4D+3]

        h_act = F.silu(self.h1(pooled))
        v_global = self.fine(h_act)

        # DeepSets per-cell additive branch
        c_act = F.silu(self.cell1(z))
        v_cell = self.cell2(c_act).sum(dim=1)
        out = (v_global + v_cell).float()
        if self.num_bins == 0:
            return out.squeeze(-1)
        return out

    def forward_raw(
        self,
        rel_tok: torch.Tensor,
        low_tok: torch.Tensor,
        edges: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        """Returns scalar value in 1,000-pt units (shape `[B]`, float32)."""
        out = self.forward_head(rel_tok, low_tok, edges, scalars)
        if self.num_bins > 0:
            probs = F.softmax(out, dim=-1)
            return (probs * self.bin_values_pts).sum(dim=-1) / SCALAR_SCALE
        return out

    def logits_to_pts(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.bin_values_pts).sum(dim=-1)

    def hl_gauss_loss(self, logits: torch.Tensor, target_pts: torch.Tensor) -> torch.Tensor:
        """Sqrt-space HL-Gauss soft cross-entropy loss (Farebrother et al., ICML 2024)."""
        z_y = (torch.sqrt(target_pts.clamp(min=0.0) / SCALAR_SCALE + 1.0) - 1.0).clamp(
            0.0, self.hl_z_max
        )
        inv_s_sqrt2 = 1.0 / (self.hl_sigma * math.sqrt(2.0))
        cdf = 0.5 * (1.0 + torch.erf((self.bin_edges_z.unsqueeze(0) - z_y.unsqueeze(1)) * inv_s_sqrt2))
        target_probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def forward(
        self,
        rel_tok: torch.Tensor,
        low_tok: torch.Tensor,
        edges: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        """Returns value in raw game points (shape `[B]`, float32)."""
        out = self.forward_head(rel_tok, low_tok, edges, scalars)
        if self.num_bins > 0:
            return self.logits_to_pts(out)
        return out * SCALAR_SCALE


@torch.no_grad()
def ema_update_(target: nn.Module, src: nn.Module, tau: float) -> None:
    t_params = [p.data for p in target.parameters()]
    s_params = [p.data for p in src.parameters()]
    torch._foreach_lerp_(t_params, s_params, tau)


def unclipped_huber_loss(pred_raw: torch.Tensor, target_pts: torch.Tensor, delta: float = 50.0) -> torch.Tensor:
    """Exact match to RelNet v3-Pure loss: Huber in 1,000-pt units with wide delta=50.0 (50k pts)."""
    target_raw = target_pts / SCALAR_SCALE
    return F.huber_loss(pred_raw, target_raw, reduction="mean", delta=delta)
