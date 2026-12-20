"""Matched internal controls and multistate time-coordinate layer for Block PTD.

All mixer ablations share the exact same CausalControlFrontEnd (RMSNorm +
depthwise causal conv4 + u, T, r projections) and readout (x + W_o(r * state))
as BlockPTDLayer (roadmap pages 1, 4, 7, 11, 12).

Note on prior-art comparators:
- BMRUStyleBlockLayer and NFSMBlockLayer are clean, self-contained local
  re-implementations inspired by the mechanisms described in the roadmap
  (parallel cumulative/bistable updates and Q-state parallel matrix scans),
  not verbatim third-party checkpoints or official codebases.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F
from .layer import (
    CausalControlFrontEnd,
    blelloch_exclusive_scan_affine,
    blelloch_exclusive_scan_binary,
    neutral_relax,
    serial_exclusive_scan_affine,
    serial_exclusive_scan_binary,
    sgn_pos,
)


def compute_time_uniform_anchors(
    q: int,
    *,
    u_ref: float = 0.8,
    a_min: float = -1.2,
    a_max: float = 1.2,
    zero_margin: float = 0.02,
) -> list[float]:
    """Compute Q ordered anchors (even Q >= 2) uniform in remaining crossing time.

    For the negative half [a_min, -zero_margin], l(x) = int_x^0 dm / (m - m^3 + u_ref)
    is strictly decreasing (roadmap page 12). We pick Q/2 anchors equally spaced in
    l(x) and mirror them to the positive half [+zero_margin, a_max].
    """
    if q < 2 or q % 2 != 0:
        raise ValueError("Require even Q >= 2.")
    from scipy.integrate import quad
    from scipy.optimize import brentq
    u_fold = 2.0 / (3.0 * math.sqrt(3.0))
    if u_ref <= u_fold:
        raise ValueError(f"u_ref={u_ref} must exceed fold u*={u_fold:.6f}.")
    half = q // 2
    lo = float(a_min)
    hi = -abs(float(zero_margin))

    def crossing_time(x: float) -> float:
        val, _ = quad(lambda m: 1.0 / (m - m * m * m + u_ref), x, 0.0, epsabs=1e-12, epsrel=1e-12)
        return float(val)

    t_max = crossing_time(lo)
    t_min = crossing_time(hi)
    if half == 1:
        return [-1.0, 1.0]

    neg_anchors: list[float] = []
    # Space uniformly across remaining crossing time [t_min, t_max] (descending x from -zero_margin to a_min, then reverse).
    for i in range(half):
        frac = i / (half - 1)
        target_t = t_max * (1.0 - frac) + t_min * frac
        if i == 0:
            neg_anchors.append(lo)
        elif i == half - 1:
            neg_anchors.append(hi)
        else:
            x = brentq(lambda xv: crossing_time(xv) - target_t, lo, hi, xtol=1e-12)
            neg_anchors.append(float(x))
    pos_anchors = [-x for x in reversed(neg_anchors)]
    return neg_anchors + pos_anchors


class SaturatingAccumulatorLayer(nn.Module):
    """Hard/bounded monostable leaky accumulator with identical routing (no fold/barrier)."""

    def __init__(
        self,
        d_model: int,
        *,
        steps_per_token: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        decay: float = 1.0,
        bound: float = 2.0,
        learnable_decay: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.steps_per_token = steps_per_token
        self.bound = float(bound)
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.out_proj = nn.Linear(d_model, d_model)
        if learnable_decay:
            self.raw_decay = nn.Parameter(torch.full((d_model,), math.log(math.exp(decay) - 1.0)))
        else:
            self.register_buffer("fixed_decay", torch.full((d_model,), float(decay)))
            self.raw_decay = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask)
        batch, length, dim = u.shape
        decay = F.softplus(self.raw_decay) if self.raw_decay is not None else self.fixed_decay
        m = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype)
        inv_k = 1.0 / float(self.steps_per_token)
        outs = []
        for tok in range(length):
            ut = u[:, tok, :]
            h = t[:, tok, :] * inv_k
            for _ in range(self.steps_per_token):
                # Smooth saturating accumulator (no double well / cubic barrier).
                m = m + h * (-decay * m + ut)
                m = self.bound * torch.tanh(m / self.bound)
            outs.append(m)
        m_seq = torch.stack(outs, dim=1)
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_seq}
        return y


class ContinuousSerialPTDLayer(nn.Module):
    """Fully continuous unreset cubic ODE reference (no block boundary reset)."""

    def __init__(
        self,
        d_model: int,
        *,
        steps_per_token: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.steps_per_token = steps_per_token
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask)
        batch, length, dim = u.shape
        m = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype)
        inv_k = 1.0 / float(self.steps_per_token)
        outs = []
        for tok in range(length):
            ut = u[:, tok, :]
            h = t[:, tok, :] * inv_k
            for _ in range(self.steps_per_token):
                m = m + h * (m - m * m * m + ut)
            outs.append(m)
        m_seq = torch.stack(outs, dim=1)
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_seq}
        return y


class LearnedTwoStateBlockLayer(nn.Module):
    """Identical routing & two-entry block scan with a learned neural block flow.

    Replaces the physical cubic ODE inside each block by a compact per-channel
    neural transition cell mapping (m, u_t, T_t) -> m_next (roadmap pages 1, 4, 11).
    """

    def __init__(
        self,
        d_model: int,
        *,
        block_size: int = 8,
        hidden_dim: int = 16,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        tau: float = 0.25,
        per_token_steps: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.block_size = block_size
        self.tau = float(tau)
        self.per_token_steps = per_token_steps
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        # Small elementwise neural flow cell shared across channels (preserves exact d-channel structure).
        self.cell = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),  # (forget_logit, candidate)
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def _run_block(self, u_blk: torch.Tensor, t_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, j_len, blk, dim = u_blk.shape
        m_neg = torch.full((batch, j_len, dim), -1.0, device=u_blk.device, dtype=u_blk.dtype)
        m_pos = torch.full((batch, j_len, dim), 1.0, device=u_blk.device, dtype=u_blk.dtype)
        hn, hp = [], []
        for k in range(blk):
            uk = u_blk[:, :, k, :]
            tk = t_blk[:, :, k, :]
            for _ in range(self.per_token_steps):
                inp_n = torch.stack([m_neg, uk, tk], dim=-1)
                inp_p = torch.stack([m_pos, uk, tk], dim=-1)
                gn, cn = self.cell(inp_n).chunk(2, dim=-1)
                gp, cp = self.cell(inp_p).chunk(2, dim=-1)
                gn = torch.sigmoid(gn.squeeze(-1)) * (tk > 0).to(u_blk.dtype)
                gp = torch.sigmoid(gp.squeeze(-1)) * (tk > 0).to(u_blk.dtype)
                cn = 1.5 * torch.tanh(cn.squeeze(-1))
                cp = 1.5 * torch.tanh(cp.squeeze(-1))
                m_neg = (1.0 - gn) * m_neg + gn * cn
                m_pos = (1.0 - gp) * m_pos + gp * cp
            hn.append(m_neg)
            hp.append(m_pos)
        return torch.stack(hn, dim=2), torch.stack(hp, dim=2), m_neg, m_pos

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard"] = "soft",
        tau: float | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        tau_val = self.tau if tau is None else float(tau)
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask)
        batch, length, dim = u.shape
        j_len = (length + self.block_size - 1) // self.block_size
        l_pad = j_len * self.block_size
        if l_pad > length:
            u_pad = F.pad(u, (0, 0, 0, l_pad - length))
            t_pad = F.pad(t, (0, 0, 0, l_pad - length))
        else:
            u_pad, t_pad = u, t
        u_blk = u_pad.reshape(batch, j_len, self.block_size, dim)
        t_blk = t_pad.reshape(batch, j_len, self.block_size, dim)
        mn, mp, end_neg, end_pos = self._run_block(u_blk, t_blk)

        s0 = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype)
        if mode == "soft":
            q_neg = torch.sigmoid(end_neg / tau_val)
            q_pos = torch.sigmoid(end_pos / tau_val)
            a = q_pos - q_neg
            c = q_neg
            p0 = torch.zeros((batch, dim), device=u.device, dtype=u.dtype)
            p_in = blelloch_exclusive_scan_affine(a, c, p0)
            p_tok = p_in.unsqueeze(2).expand(batch, j_len, self.block_size, dim)
            m_sel = ((1.0 - p_tok) * mn + p_tok * mp).reshape(batch, l_pad, dim)[:, :length, :]
        else:
            f_neg = sgn_pos(end_neg)
            f_pos = sgn_pos(end_pos)
            s_in = blelloch_exclusive_scan_binary(f_neg, f_pos, s0)
            s_tok = s_in.unsqueeze(2).expand(batch, j_len, self.block_size, dim)
            m_sel = torch.where(s_tok >= 0, mp, mn).reshape(batch, l_pad, dim)[:, :length, :]

        if valid_mask is not None:
            m_sel = torch.where(valid_mask.unsqueeze(-1), m_sel, torch.zeros_like(m_sel))
        y = x + self.out_proj(r * m_sel)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_sel, "end_neg": end_neg, "end_pos": end_pos}
        return y


class BMRUStyleBlockLayer(nn.Module):
    """Parallel cumulative/bistable-inspired baseline sharing the exact same front end.

    Uses associative forget/write linear recurrence (cumulative evidence across tokens)
    with a learned bistable/sharpened output nonlinearity (no within-block ODE trajectory).
    """

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.proj_a = nn.Linear(d_model, d_model)
        self.proj_c = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.sharpness = nn.Parameter(torch.full((d_model,), 2.0))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        u, t, r, z, _ = self.front_end(x, valid_mask=valid_mask)
        # Parallel associative update m_t = a_t * m_{t-1} + c_t, modulated by T_t and u_t.
        dt_scale = torch.sigmoid(self.proj_a(z))
        a = torch.exp(-t * dt_scale)
        c = (1.0 - a) * torch.tanh(0.5 * u + self.proj_c(z))
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            a = torch.where(vm, a, torch.ones_like(a))
            c = torch.where(vm, c, torch.zeros_like(c))
        init = torch.full((x.shape[0], self.d_model), -1.0, device=x.device, dtype=x.dtype)
        m_prev = blelloch_exclusive_scan_affine(a, c, init)
        m = a * m_prev + c
        m_bistable = torch.tanh(F.softplus(self.sharpness) * m)
        if valid_mask is not None:
            m_bistable = torch.where(valid_mask.unsqueeze(-1), m_bistable, torch.zeros_like(m_bistable))
        y = x + self.out_proj(r * m_bistable)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_bistable}
        return y


class GRUFrontEndLayer(nn.Module):
    """Standard GRU sharing the identical CausalControlFrontEnd and readout."""

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        # Feed (u, T, z) -> d_model via linear, or directly (u, T) per channel; use full GRU for strong baseline.
        self.in_proj = nn.Linear(3 * d_model, d_model)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        u, t, r, z, _ = self.front_end(x, valid_mask=valid_mask)
        inp = self.in_proj(torch.cat([u, t, z], dim=-1))
        h0 = torch.zeros(1, x.shape[0], self.d_model, device=x.device, dtype=x.dtype)
        m_seq, _ = self.gru(inp, h0)
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_seq}
        return y


def _compose_state_maps_hard(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Compose integer transition tables f, g: (B, J, D, Q) where table[..., s] in {0..Q-1}."""
    return torch.gather(g, dim=-1, index=f)


def _exclusive_scan_q_hard(tables: torch.Tensor, init_idx: torch.Tensor) -> torch.Tensor:
    """Blelloch exclusive scan of Q-state transition maps tables: (B, J, D, Q)."""
    batch, j_len, dim, q = tables.shape
    if j_len == 1:
        return init_idx.unsqueeze(1)
    p2 = 1 << (j_len - 1).bit_length()
    ident = torch.arange(q, device=tables.device, dtype=tables.dtype).view(1, 1, 1, q)
    if p2 > j_len:
        pad = ident.expand(batch, p2 - j_len, dim, q)
        a = torch.cat([tables, pad], dim=1)
    else:
        a = tables
    levels = p2.bit_length() - 1
    tree = [a]
    for _ in range(levels):
        prev = tree[-1]
        tree.append(_compose_state_maps_hard(prev[:, 0::2], prev[:, 1::2]))
    pref = ident.expand(batch, 1, dim, q).clone()
    for lvl in range(levels - 1, -1, -1):
        left = tree[lvl][:, 0::2]
        right_pref = _compose_state_maps_hard(pref, left)
        pref = torch.stack([pref, right_pref], dim=2).reshape(batch, -1, dim, q)
    pref = pref[:, :j_len]
    idx = init_idx.view(batch, 1, dim, 1).expand(batch, j_len, dim, 1)
    return torch.gather(pref, dim=-1, index=idx).squeeze(-1)


def _exclusive_scan_markov_mats(mats: torch.Tensor, init_dist: torch.Tensor) -> torch.Tensor:
    """Exclusive prefix scan of row-stochastic transition matrices mats: (B, J, D, Q, Q).

    Convention: next_dist = cur_dist @ M, so composition of M1 then M2 is M1 @ M2.
    """
    batch, j_len, dim, q, _ = mats.shape
    if j_len == 1:
        return init_dist.unsqueeze(1)
    p2 = 1 << (j_len - 1).bit_length()
    eye = torch.eye(q, device=mats.device, dtype=mats.dtype).view(1, 1, 1, q, q)
    if p2 > j_len:
        a = torch.cat([mats, eye.expand(batch, p2 - j_len, dim, q, q)], dim=1)
    else:
        a = mats
    levels = p2.bit_length() - 1
    tree = [a]
    for _ in range(levels):
        prev = tree[-1]
        tree.append(torch.matmul(prev[:, 0::2], prev[:, 1::2]))
    pref = eye.expand(batch, 1, dim, q, q).clone()
    for lvl in range(levels - 1, -1, -1):
        left = tree[lvl][:, 0::2]
        right_pref = torch.matmul(pref, left)
        pref = torch.stack([pref, right_pref], dim=2).reshape(batch, -1, dim, q, q)
    pref = pref[:, :j_len]
    # init_dist: (B, D, Q) -> (B, 1, D, 1, Q) @ (B, J, D, Q, Q) -> (B, J, D, Q)
    return torch.matmul(init_dist.view(batch, 1, dim, 1, q), pref).squeeze(-2)


class NFSMBlockLayer(nn.Module):
    """Learned Q-state finite-state machine parallel scan sharing the same front end."""

    def __init__(
        self,
        d_model: int,
        *,
        num_states: int = 4,
        block_size: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        tau: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_states = num_states
        self.block_size = block_size
        self.tau = float(tau)
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        # Map summarized block features (mean u, mean T, last u, last T) -> per-channel QxQ logits.
        self.proj_mat = nn.Linear(4, num_states * num_states)
        self.state_values = nn.Parameter(torch.linspace(-1.0, 1.0, num_states))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard"] = "soft",
        tau: float | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        tau_val = self.tau if tau is None else float(tau)
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask)
        batch, length, dim = u.shape
        q = self.num_states
        j_len = (length + self.block_size - 1) // self.block_size
        l_pad = j_len * self.block_size
        u_pad = F.pad(u, (0, 0, 0, l_pad - length)) if l_pad > length else u
        t_pad = F.pad(t, (0, 0, 0, l_pad - length)) if l_pad > length else t
        u_blk = u_pad.reshape(batch, j_len, self.block_size, dim)
        t_blk = t_pad.reshape(batch, j_len, self.block_size, dim)
        feats = torch.stack(
            [u_blk.mean(dim=2), t_blk.mean(dim=2), u_blk[:, :, -1, :], t_blk[:, :, -1, :]],
            dim=-1,
        )  # (B, J, D, 4)
        logits = self.proj_mat(feats).reshape(batch, j_len, dim, q, q)
        init_dist = torch.zeros(batch, dim, q, device=u.device, dtype=u.dtype)
        init_dist[:, :, 0] = 1.0
        if mode == "soft":
            mats = F.softmax(logits / max(tau_val, 1e-3), dim=-1)
            dist_in = _exclusive_scan_markov_mats(mats, init_dist)
        else:
            tables = logits.argmax(dim=-1)
            init_idx = torch.zeros(batch, dim, device=u.device, dtype=torch.long)
            idx_in = _exclusive_scan_q_hard(tables, init_idx)
            dist_in = F.one_hot(idx_in, num_classes=q).to(u.dtype)

        # Token-level readout combines incoming state dist with local drive u, T.
        state_val = (dist_in * self.state_values.view(1, 1, 1, q)).sum(dim=-1)  # (B, J, D)
        state_tok = state_val.unsqueeze(2).expand(batch, j_len, self.block_size, dim).reshape(batch, l_pad, dim)[:, :length, :]
        m_seq = torch.tanh(state_tok + 0.5 * u * t)
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_seq, "dist_in": dist_in}
        return y


class TimeCoordMultistateLayer(nn.Module):
    """Q-anchor multistate Block PTD layer in time or state coordinates (page 12).

    Propagates Q ordered anchors per channel through each block's cubic Euler flow,
    quantizes each endpoint to the nearest anchor (hard) or Boltzmann distribution
    over anchor distances (soft), and scans the resulting Q-entry maps associatively.
    """

    def __init__(
        self,
        d_model: int,
        *,
        num_anchors: int = 4,
        anchor_mode: Literal["time_uniform", "state_uniform", "learned"] = "time_uniform",
        u_ref: float = 0.8,
        a_min: float = -1.2,
        a_max: float = 1.2,
        zero_margin: float = 0.02,
        block_size: int = 8,
        steps_per_token: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        neutral_s: float = 0.0,
        tau: float = 0.15,
    ) -> None:
        super().__init__()
        if num_anchors < 2:
            raise ValueError("num_anchors must be >= 2.")
        self.d_model = d_model
        self.num_anchors = num_anchors
        self.anchor_mode = anchor_mode
        self.a_min = float(a_min)
        self.a_max = float(a_max)
        self.block_size = block_size
        self.steps_per_token = steps_per_token
        self.neutral_s = float(neutral_s)
        self.tau = float(tau)

        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.out_proj = nn.Linear(d_model, d_model)

        if anchor_mode == "time_uniform":
            init_anchors = compute_time_uniform_anchors(
                num_anchors, u_ref=u_ref, a_min=a_min, a_max=a_max, zero_margin=zero_margin
            )
            self.register_buffer("fixed_anchors", torch.tensor(init_anchors, dtype=torch.float32))
            self.raw_gaps = None
        elif anchor_mode == "state_uniform":
            init_anchors = torch.linspace(a_min, a_max, num_anchors).tolist()
            self.register_buffer("fixed_anchors", torch.tensor(init_anchors, dtype=torch.float32))
            self.raw_gaps = None
        elif anchor_mode == "learned":
            # Ordered parameterization inside [a_min, a_max] via softmax gaps.
            self.register_buffer("fixed_anchors", None)
            self.raw_gaps = nn.Parameter(torch.zeros(d_model, num_anchors - 1))
        else:
            raise ValueError(f"Unknown anchor_mode: {anchor_mode}")

    def get_anchors(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return ordered anchors of shape (d_model, Q)."""
        if self.raw_gaps is None:
            return self.fixed_anchors.to(device=device, dtype=dtype).unsqueeze(0).expand(self.d_model, -1)
        gaps = F.softmax(self.raw_gaps, dim=-1) * (self.a_max - self.a_min)
        # Ensure minimum positive spacing? Softmax gaps are already > 0.
        cum = torch.cumsum(gaps, dim=-1)
        first = torch.zeros(self.d_model, 1, device=device, dtype=dtype)
        return self.a_min + torch.cat([first, cum], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard"] = "soft",
        tau: float | None = None,
        return_diagnostics: bool = False,
        **_,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        tau_val = self.tau if tau is None else float(tau)
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask)
        batch, length, dim = u.shape
        q = self.num_anchors
        anchors = self.get_anchors(u.device, u.dtype)  # (D, Q)

        j_len = (length + self.block_size - 1) // self.block_size
        l_pad = j_len * self.block_size
        u_pad = F.pad(u, (0, 0, 0, l_pad - length)) if l_pad > length else u
        t_pad = F.pad(t, (0, 0, 0, l_pad - length)) if l_pad > length else t
        u_blk = u_pad.reshape(batch, j_len, self.block_size, dim)
        t_blk = t_pad.reshape(batch, j_len, self.block_size, dim)

        # Propagate all Q anchors in parallel: m shape (B, J, D, Q).
        m = anchors.view(1, 1, dim, q).expand(batch, j_len, dim, q).clone()
        hist = []
        inv_k = 1.0 / float(self.steps_per_token)
        for k in range(self.block_size):
            uk = u_blk[:, :, k, :].unsqueeze(-1)
            hk = (t_blk[:, :, k, :] * inv_k).unsqueeze(-1)
            for _ in range(self.steps_per_token):
                m = m + hk * (m - m * m * m + uk)
            hist.append(m)
        m_hist = torch.stack(hist, dim=2)  # (B, J, blk, D, Q)
        m_end = neutral_relax(m, self.neutral_s)  # (B, J, D, Q)

        # Quantize endpoints to nearest anchor (ordered quantization preserves monotonicity!).
        # dist: (B, J, D, Q_in, Q_out)
        dist = (m_end.unsqueeze(-1) - anchors.view(1, 1, dim, 1, q)).abs()
        if mode == "hard":
            tables = dist.argmin(dim=-1)  # (B, J, D, Q_in)
            init_idx = torch.zeros(batch, dim, device=u.device, dtype=torch.long)
            idx_in = _exclusive_scan_q_hard(tables, init_idx)  # (B, J, D)
            g_idx = idx_in.view(batch, j_len, 1, dim, 1).expand(batch, j_len, self.block_size, dim, 1)
            m_sel = torch.gather(m_hist, dim=-1, index=g_idx).squeeze(-1)
            m_sel = m_sel.reshape(batch, l_pad, dim)[:, :length, :]
        else:
            # Soft quantization over anchors.
            mats = F.softmax(-dist / max(tau_val, 1e-4), dim=-1)  # (B, J, D, Q_in, Q_out)
            init_dist = torch.zeros(batch, dim, q, device=u.device, dtype=u.dtype)
            init_dist[:, :, 0] = 1.0
            dist_in = _exclusive_scan_markov_mats(mats, init_dist)  # (B, J, D, Q)
            m_sel = (m_hist * dist_in.unsqueeze(2)).sum(dim=-1)
            m_sel = m_sel.reshape(batch, l_pad, dim)[:, :length, :]

        if valid_mask is not None:
            m_sel = torch.where(valid_mask.unsqueeze(-1), m_sel, torch.zeros_like(m_sel))
        y = x + self.out_proj(r * m_sel)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            return y, {"m_seq": m_sel, "m_end": m_end, "anchors": anchors}
        return y
