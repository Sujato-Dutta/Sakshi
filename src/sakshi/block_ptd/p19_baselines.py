"""P1.9-E comparative baselines: MinMaxRNC-inspired and DeltaProduct-inspired layers.

Attribution note:
Both classes are clean, self-contained local re-implementations capturing the core
parallel-scan mechanisms cited in the P1.9 novelty audit (not official repo checkpoints):
- MinMaxRNCLayer: tropical/min-max gated parallel recurrence with signed permutation
  mixing and residual highway stability.
- DeltaProductLayer: multi-step generalized Householder (I - beta k k^T) parallel
  delta-rule state transition applied per token in a compact matrix memory.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .layer import CausalDepthwiseConv, RMSNorm
from .transport_phase import _make_fixed_perm_bank, _soft_scan_affine_mat


class MinMaxRNCLayer(nn.Module):
    """Compact MinMax Recurrent Neural Cascade-inspired parallel layer."""

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        n_perms: int = 4,
        dt_input_dim: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.norm = RMSNorm(d_model)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_width)
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        self.proj_u = nn.Linear(d_model, d_model)
        self.proj_g = nn.Linear(d_model, d_model)
        self.proj_r = nn.Linear(d_model, d_model)
        self.proj_perm = nn.Linear(d_model, n_perms)
        self.register_buffer("perm_bank", _make_fixed_perm_bank(d_model, n_perms))
        p_mats = torch.zeros(n_perms, d_model, d_model, dtype=torch.float32)
        for k in range(n_perms):
            for i in range(d_model):
                p_mats[k, i, int(self.perm_bank[k, i].item())] = 1.0
        self.register_buffer("perm_mats", p_mats)
        self.out_proj = nn.Linear(d_model, d_model)

    def carried_state_floats(self, seq_len: int) -> int:
        return (self.conv.kernel_size - 1 + 1) * self.d_model

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        x_in = x + self.dt_proj(dt_scale) if (self.dt_proj is not None and dt_scale is not None) else x
        z, _ = self.conv(self.norm(x_in), valid_mask=valid_mask)
        u = torch.tanh(self.proj_u(z))
        # Multiplicative dt decay-like min/max gating (parallelizable affine-permutation proxy
        # + smooth tropical clamp envelope over transported state).
        dt = dt_scale.clamp_min(0.0) if dt_scale is not None else torch.ones_like(u[..., :1])
        g = torch.sigmoid(self.proj_g(z))
        a = torch.exp(-F.softplus(self.proj_g(z)) * dt * 0.5)
        r = torch.sigmoid(self.proj_r(z))
        pw = F.softmax(self.proj_perm(z), dim=-1)
        p_mat = torch.einsum("blk,kij->blij", pw, self.perm_mats.to(device=x.device, dtype=x.dtype))
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            a = torch.where(vm, a, torch.ones_like(a))
            u = torch.where(vm, u, torch.zeros_like(u))
            p_mat = torch.where(valid_mask.view(x.shape[0], x.shape[1], 1, 1), p_mat, torch.eye(self.d_model, device=x.device, dtype=x.dtype))
        # Smooth cascade: affine-permuted carry composed with elementwise soft-min/max clip!
        # h_t = max(min(a_t * (P_t h_{t-1}) + (1-a_t)*u_t, upper), lower) -> use exact scan + bounded cascade!
        b = (1.0 - a) * u
        h0 = torch.zeros(x.shape[0], self.d_model, device=x.device, dtype=x.dtype)
        h_lin = _soft_scan_affine_mat(a.unsqueeze(-1) * p_mat, b, h0)
        # Cascade second stage: smooth max-min gating across adjacent shifted inputs (preserves O(log L)!).
        h_shift = torch.roll(h_lin, shifts=1, dims=-1)
        s_min = h_lin - F.softplus(h_lin - h_shift)       # smooth min(h_lin, h_shift)
        s_max = h_shift + F.softplus(h_lin - h_shift)     # smooth max(h_lin, h_shift)
        h_out = g * s_max + (1.0 - g) * s_min
        if valid_mask is not None:
            h_out = torch.where(valid_mask.unsqueeze(-1), h_out, torch.zeros_like(h_out))
        y = x + self.out_proj(r * h_out)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class DeltaProductLayer(nn.Module):
    """Compact DeltaProduct-inspired multi-Householder delta-rule parallel state layer."""

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        state_dim: int = 8,
        n_householder: int = 2,
        dt_input_dim: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim
        self.n_householder = n_householder
        self.norm = RMSNorm(d_model)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_width)
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        # Keep total params closely matched to TPM/GRU (~3.4k at d=16!).
        self.proj_k = nn.Linear(d_model, n_householder * state_dim)
        self.proj_v = nn.Linear(d_model, n_householder * state_dim)
        self.proj_beta = nn.Linear(d_model, n_householder)
        self.proj_q = nn.Linear(d_model, state_dim)
        self.proj_g = nn.Linear(d_model, state_dim)
        self.out_proj = nn.Linear(state_dim, d_model)

    def carried_state_floats(self, seq_len: int) -> int:
        # Matrix state S in R^{state_dim x state_dim} + conv cache.
        return (self.conv.kernel_size - 1) * self.d_model + self.state_dim * self.state_dim

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        x_in = x + self.dt_proj(dt_scale) if (self.dt_proj is not None and dt_scale is not None) else x
        z, _ = self.conv(self.norm(x_in), valid_mask=valid_mask)
        sd = self.state_dim
        nh = self.n_householder
        k_all = F.normalize(self.proj_k(z).reshape(batch, length, nh, sd), dim=-1, eps=1e-6)
        v_all = torch.tanh(self.proj_v(z).reshape(batch, length, nh, sd))
        beta = 2.0 * torch.sigmoid(self.proj_beta(z))  # [0, 2] allows reflections (Householder)!
        q = F.normalize(self.proj_q(z), dim=-1, eps=1e-6)
        g = torch.sigmoid(self.proj_g(z))
        dt = dt_scale.clamp_min(0.0) if dt_scale is not None else torch.ones_like(beta[..., :1])
        # Compose n_householder updates per token into a single affine matrix map on S:
        # S_t = A_t S_{t-1} + B_t where A_t = prod (I - beta_j k_j k_j^T)!
        eye = torch.eye(sd, device=x.device, dtype=x.dtype).view(1, 1, sd, sd)
        a_tok = eye.expand(batch, length, sd, sd).clone()
        b_tok = torch.zeros(batch, length, sd, sd, device=x.device, dtype=x.dtype)
        for j in range(nh):
            kj = k_all[:, :, j, :]  # (B, L, sd)
            vj = v_all[:, :, j, :]
            bj = (beta[:, :, j] * dt.squeeze(-1).clamp_max(2.0) * 0.5).view(batch, length, 1, 1)
            hh = eye - bj * torch.einsum("bli,blj->blij", kj, kj)
            add = bj * torch.einsum("bli,blj->blij", vj, kj)
            a_tok = torch.matmul(hh, a_tok)
            b_tok = torch.matmul(hh, b_tok) + add
        if valid_mask is not None:
            vm = valid_mask.view(batch, length, 1, 1)
            a_tok = torch.where(vm, a_tok, eye)
            b_tok = torch.where(vm, b_tok, torch.zeros_like(b_tok))

        # Apply parallel scan column-by-column on the state vector s = S @ q (or full S in R^{sd x sd}!).
        # Exact matrix affine scan via vectorized flattening over sd output dims:
        # S_t = A_t S_{t-1} + B_t => each column c satisfies s_c(t) = A_t s_c(t-1) + B_t[:, :, :, c]!
        s_init = torch.zeros(batch * sd, sd, device=x.device, dtype=x.dtype)
        a_rep = a_tok.unsqueeze(1).expand(batch, sd, length, sd, sd).reshape(batch * sd, length, sd, sd)
        # Permute b_tok (B, L, row, col) -> (B, col, L, row)
        b_rep = b_tok.permute(0, 3, 1, 2).reshape(batch * sd, length, sd)
        s_cols = _soft_scan_affine_mat(a_rep, b_rep, s_init).reshape(batch, sd, length, sd).permute(0, 2, 3, 1)  # (B, L, row, col)
        read = torch.einsum("blrc,blc->blr", s_cols, q)
        if valid_mask is not None:
            read = torch.where(valid_mask.unsqueeze(-1), read, torch.zeros_like(read))
        y = x + self.out_proj(g * read)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y
