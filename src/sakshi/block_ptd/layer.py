"""Causal two-timescale Block PTD sequence layer and model.

Implements pages 5-7, 10 of the 12 Dec 2026 PTD research roadmap:
- Causal front end without same-layer feedback:
    z_t = Conv_causal4(RMSNorm(x))_t
    u_t = 2 tanh(W_u z_t)
    T_t = t_min + (t_max - t_min) sigmoid(W_T z_t)   (defaults: 0.1, 0.6)
    r_t = sigmoid(W_r z_t)
- Within-block elementwise Euler dynamics (K steps per token, B tokens per block):
    m <- m + (T_t / K) * (m - m^3 + u_t)
  with optional exact neutral relaxation Phi_S at block boundaries.
- Dual-entry speculative histories s in {-1, +1} per block:
    F_b(s) = sgn_+(m_{b,s}^{end})   (sign at 0 defined as +1)
- Exact associative prefix scan in hard mode (serial, Blelloch tree, or last-write)
  and exact affine two-state marginal scan in soft training mode.
- Optional explicit learned orientation bit (allows all four unary maps including flip;
  disabled by default and labeled separately per roadmap page 7).
- Exact streaming decode (single active branch, conv cache, m, s, block offset)
  matching batched prefill including staggered offsets, padding, and document resets.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


ORDER_PROOF_MAX_H = 1.0 / 11.0


def sgn_pos(x: torch.Tensor) -> torch.Tensor:
    """Sign function with sgn_+(0) = +1."""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def neutral_relax(m: torch.Tensor, s_duration: float) -> torch.Tensor:
    """Exact flow of m' = m - m^3 for neutral time S >= 0 (draft Eq. 4)."""
    if s_duration == 0.0:
        return m
    e = math.exp(-2.0 * s_duration)
    return m * torch.rsqrt(e + (1.0 - e) * m * m)


def ste_sgn_pos(x: torch.Tensor) -> torch.Tensor:
    """Hard sgn_+ forward with clipped identity straight-through backward."""
    hard = sgn_pos(x)
    # Surrogate derivative is 1 on [-1, 1] and 0 outside.
    surrogate = x.clamp(-1.0, 1.0)
    return hard.detach() + (surrogate - surrogate.detach())


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class CausalDepthwiseConv(nn.Module):
    """Depthwise causal 1D convolution with streaming cache and document-reset support."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=True)

    def initial_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch, self.dim, self.kernel_size - 1, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cache: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, D)
        batch, length, dim = x.shape
        if self.kernel_size == 1:
            out = self.conv(x.transpose(1, 2)).transpose(1, 2)
            empty = torch.zeros(batch, dim, 0, device=x.device, dtype=x.dtype)
            return out, empty

        if reset_mask is not None and bool(reset_mask.any()):
            # Exact document-boundary reset: clear conv history whenever reset_mask[b, t] is True.
            # Uses the exact same fixed tap accumulation order as prefill for FP32 bit-exactness.
            buf = self.initial_cache(batch, x.device, x.dtype) if cache is None else cache.clone()
            outs = []
            w = self.conv.weight.squeeze(1)  # (D, K)
            bias = self.conv.bias
            for t in range(length):
                rm = reset_mask[:, t : t + 1].unsqueeze(-1)  # (B, 1, 1)
                buf = torch.where(rm, torch.zeros_like(buf), buf)
                xt = x[:, t, :]
                window = torch.cat([buf, xt.unsqueeze(-1)], dim=-1)  # (B, D, K)
                y = bias
                for tap in range(self.kernel_size):
                    y = y + window[:, :, tap] * w[:, tap]
                if valid_mask is not None:
                    vm = valid_mask[:, t : t + 1]
                    buf_next = window[:, :, 1:]
                    buf = torch.where(vm.unsqueeze(-1), buf_next, buf)
                    y = torch.where(vm, y, torch.zeros_like(y))
                else:
                    buf = window[:, :, 1:]
                outs.append(y)
            return torch.stack(outs, dim=1), buf

        xt = x.transpose(1, 2)  # (B, D, L)
        if valid_mask is not None and not bool(valid_mask.all()):
            # Skip padding tokens in conv cache updates to preserve padding invariance.
            buf = self.initial_cache(batch, x.device, x.dtype) if cache is None else cache
            w = self.conv.weight.squeeze(1)
            bias = self.conv.bias
            outs = []
            for t in range(length):
                cur = x[:, t, :]
                window = torch.cat([buf, cur.unsqueeze(-1)], dim=-1)
                y = bias
                for tap in range(self.kernel_size):
                    y = y + window[:, :, tap] * w[:, tap]
                vm = valid_mask[:, t : t + 1]
                buf = torch.where(vm.unsqueeze(-1), window[:, :, 1:], buf)
                y = torch.where(vm, y, torch.zeros_like(y))
                outs.append(y)
            return torch.stack(outs, dim=1), buf

        if cache is None:
            padded = F.pad(xt, (self.kernel_size - 1, 0))
        else:
            padded = torch.cat([cache, xt], dim=-1)
        # Fixed tap-order accumulation matches streaming/reset bit-for-bit in FP32.
        w = self.conv.weight.squeeze(1)  # (D, K)
        out = self.conv.bias.view(1, self.dim, 1)
        for tap in range(self.kernel_size):
            out = out + padded[:, :, tap : tap + length] * w[:, tap].view(1, self.dim, 1)
        out = out.transpose(1, 2)
        new_cache = padded[:, :, -(self.kernel_size - 1) :]
        return out, new_cache


class CausalControlFrontEnd(nn.Module):
    """Shared causal front end: RMSNorm -> depthwise causal conv4 -> (u, T, r)."""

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
        if not (0.0 < t_min <= t_max):
            raise ValueError("Require 0 < t_min <= t_max.")
        self.d_model = d_model
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.u_max = float(u_max)
        self.norm = RMSNorm(d_model)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_width)
        self.proj_u = nn.Linear(d_model, d_model)
        self.proj_t = nn.Linear(d_model, d_model)
        self.proj_r = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        *,
        conv_cache: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        z, new_cache = self.conv(h, cache=conv_cache, valid_mask=valid_mask, reset_mask=reset_mask)
        u = self.u_max * torch.tanh(self.proj_u(z))
        t = self.t_min + (self.t_max - self.t_min) * torch.sigmoid(self.proj_t(z))
        r = torch.sigmoid(self.proj_r(z))
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            t = torch.where(vm, t, torch.zeros_like(t))
            u = torch.where(vm, u, torch.zeros_like(u))
            r = torch.where(vm, r, torch.zeros_like(r))
        return u, t, r, z, new_cache


def _compose_binary_maps(
    f_neg: torch.Tensor,
    f_pos: torch.Tensor,
    g_neg: torch.Tensor,
    g_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose binary maps f then g on {-1, +1} (exact for all 4 unary maps)."""
    new_neg = torch.where(f_neg >= 0, g_pos, g_neg)
    new_pos = torch.where(f_pos >= 0, g_pos, g_neg)
    return new_neg, new_pos


def _compose_affine(
    a1: torch.Tensor,
    c1: torch.Tensor,
    a2: torch.Tensor,
    c2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose affine maps p -> a1*p + c1 followed by p -> a2*p + c2."""
    return a2 * a1, a2 * c1 + c2


def blelloch_exclusive_scan_binary(
    f_neg: torch.Tensor,
    f_pos: torch.Tensor,
    init_sign: torch.Tensor,
) -> torch.Tensor:
    """Work-efficient Blelloch exclusive prefix scan of binary maps along dim=1.

    f_neg, f_pos: (batch, J, d) with values in {-1, +1}.
    init_sign: (batch, d) with values in {-1, +1}.
    Returns incoming signs s_0, ..., s_{J-1} of shape (batch, J, d).
    """
    batch, j_len, dim = f_neg.shape
    if j_len == 0:
        return f_neg.clone()
    if j_len == 1:
        return init_sign.unsqueeze(1).to(f_neg.dtype)

    # Pad to power of 2 with identity map (f_neg=-1, f_pos=+1).
    p2 = 1 << (j_len - 1).bit_length()
    if p2 > j_len:
        pad_shape = (batch, p2 - j_len, dim)
        neg_pad = torch.full(pad_shape, -1.0, device=f_neg.device, dtype=f_neg.dtype)
        pos_pad = torch.full(pad_shape, 1.0, device=f_pos.device, dtype=f_pos.dtype)
        a_neg = torch.cat([f_neg, neg_pad], dim=1)
        a_pos = torch.cat([f_pos, pos_pad], dim=1)
    else:
        a_neg = f_neg.clone()
        a_pos = f_pos.clone()

    # Up-sweep (reduce) phase.
    # Use functional out-of-place level tensors so no aliasing bugs occur.
    levels = p2.bit_length() - 1
    tree_neg: list[torch.Tensor] = [a_neg]
    tree_pos: list[torch.Tensor] = [a_pos]
    for _ in range(levels):
        prev_n, prev_p = tree_neg[-1], tree_pos[-1]
        ln, lp = prev_n[:, 0::2, :], prev_p[:, 0::2, :]
        rn, rp = prev_n[:, 1::2, :], prev_p[:, 1::2, :]
        cn, cp = _compose_binary_maps(ln, lp, rn, rp)
        tree_neg.append(cn)
        tree_pos.append(cp)

    # Down-sweep phase: maintain exclusive prefix map at each node.
    pref_n = torch.full((batch, 1, dim), -1.0, device=f_neg.device, dtype=f_neg.dtype)
    pref_p = torch.full((batch, 1, dim), 1.0, device=f_pos.device, dtype=f_pos.dtype)
    for lvl in range(levels - 1, -1, -1):
        left_n = tree_neg[lvl][:, 0::2, :]
        left_p = tree_pos[lvl][:, 0::2, :]
        # Right child receives pref composed with left child.
        right_pref_n, right_pref_p = _compose_binary_maps(pref_n, pref_p, left_n, left_p)
        # Interleave [pref, right_pref] along dim=1.
        pref_n = torch.stack([pref_n, right_pref_n], dim=2).reshape(batch, -1, dim)
        pref_p = torch.stack([pref_p, right_pref_p], dim=2).reshape(batch, -1, dim)

    pref_n = pref_n[:, :j_len, :]
    pref_p = pref_p[:, :j_len, :]
    s0 = init_sign.unsqueeze(1).to(f_neg.dtype)
    return torch.where(s0 >= 0, pref_p, pref_n)


def last_write_exclusive_scan_binary(
    f_neg: torch.Tensor,
    f_pos: torch.Tensor,
    init_sign: torch.Tensor,
) -> torch.Tensor:
    """Last-write exclusive scan for monotone maps {set-, hold, set+}.

    Raises ValueError if any map is a flip (f_neg > f_pos).
    """
    if bool((f_neg > f_pos).any()):
        raise ValueError("last_write scan requires monotone maps {set-, hold, set+} (no flips).")
    batch, j_len, dim = f_neg.shape
    if j_len == 0:
        return f_neg.clone()
    if j_len == 1:
        return init_sign.unsqueeze(1).to(f_neg.dtype)

    is_write = f_neg == f_pos  # (B, J, D)
    idx = torch.arange(j_len, device=f_neg.device, dtype=torch.int64).view(1, j_len, 1).expand(batch, j_len, dim)
    write_idx = torch.where(is_write, idx, torch.full_like(idx, -1))
    # Exclusive cummax: prepend -1, take cummax over [:, :-1, :].
    pad = torch.full((batch, 1, dim), -1, device=f_neg.device, dtype=torch.int64)
    excl_write_idx = torch.cat([pad, write_idx[:, :-1, :]], dim=1)
    last_idx, _ = torch.cummax(excl_write_idx, dim=1)
    gather_idx = last_idx.clamp_min(0)
    gathered = torch.gather(f_neg, dim=1, index=gather_idx)
    return torch.where(last_idx >= 0, gathered, init_sign.unsqueeze(1).to(f_neg.dtype))


def serial_exclusive_scan_binary(
    f_neg: torch.Tensor,
    f_pos: torch.Tensor,
    init_sign: torch.Tensor,
) -> torch.Tensor:
    """Reference serial scan of binary maps along dim=1."""
    _, j_len, _ = f_neg.shape
    cur = init_sign.to(f_neg.dtype)
    outs = []
    for b in range(j_len):
        outs.append(cur)
        cur = torch.where(cur >= 0, f_pos[:, b, :], f_neg[:, b, :])
    return torch.stack(outs, dim=1) if outs else f_neg.clone()


def blelloch_exclusive_scan_affine(
    a: torch.Tensor,
    c: torch.Tensor,
    init_p: torch.Tensor,
) -> torch.Tensor:
    """Work-efficient Blelloch exclusive prefix scan for affine maps p -> a*p + c."""
    batch, j_len, dim = a.shape
    if j_len == 0:
        return a.clone()
    if j_len == 1:
        return init_p.unsqueeze(1).to(a.dtype)

    p2 = 1 << (j_len - 1).bit_length()
    if p2 > j_len:
        pad_shape = (batch, p2 - j_len, dim)
        a_pad = torch.ones(pad_shape, device=a.device, dtype=a.dtype)
        c_pad = torch.zeros(pad_shape, device=c.device, dtype=c.dtype)
        aa = torch.cat([a, a_pad], dim=1)
        cc = torch.cat([c, c_pad], dim=1)
    else:
        aa = a
        cc = c

    levels = p2.bit_length() - 1
    tree_a: list[torch.Tensor] = [aa]
    tree_c: list[torch.Tensor] = [cc]
    for _ in range(levels):
        pa, pc = tree_a[-1], tree_c[-1]
        na, nc = _compose_affine(pa[:, 0::2, :], pc[:, 0::2, :], pa[:, 1::2, :], pc[:, 1::2, :])
        tree_a.append(na)
        tree_c.append(nc)

    pref_a = torch.ones((batch, 1, dim), device=a.device, dtype=a.dtype)
    pref_c = torch.zeros((batch, 1, dim), device=c.device, dtype=c.dtype)
    for lvl in range(levels - 1, -1, -1):
        la = tree_a[lvl][:, 0::2, :]
        lc = tree_c[lvl][:, 0::2, :]
        ra, rc = _compose_affine(pref_a, pref_c, la, lc)
        pref_a = torch.stack([pref_a, ra], dim=2).reshape(batch, -1, dim)
        pref_c = torch.stack([pref_c, rc], dim=2).reshape(batch, -1, dim)

    pref_a = pref_a[:, :j_len, :]
    pref_c = pref_c[:, :j_len, :]
    p0 = init_p.unsqueeze(1).to(a.dtype)
    return pref_a * p0 + pref_c


def serial_exclusive_scan_affine(
    a: torch.Tensor,
    c: torch.Tensor,
    init_p: torch.Tensor,
) -> torch.Tensor:
    """Reference serial scan of affine maps p -> a*p + c along dim=1."""
    _, j_len, _ = a.shape
    p = init_p.to(a.dtype)
    outs = []
    for b in range(j_len):
        outs.append(p)
        p = a[:, b, :] * p + c[:, b, :]
    return torch.stack(outs, dim=1) if outs else a.clone()


def _integrate_single_block(
    u_blk: torch.Tensor,
    t_blk: torch.Tensor,
    steps_per_token: int,
    neutral_s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate both s in {-1, +1} across one block u_blk, t_blk: (batch, B, d).

    Returns (m_neg, m_pos, end_neg, end_pos) where m_* are (batch, B, d) and end_* are (batch, d).
    """
    batch, block_len, dim = u_blk.shape
    m_neg = torch.full((batch, dim), -1.0, device=u_blk.device, dtype=u_blk.dtype)
    m_pos = torch.full((batch, dim), 1.0, device=u_blk.device, dtype=u_blk.dtype)
    hist_neg = []
    hist_pos = []
    inv_k = 1.0 / float(steps_per_token)
    for k in range(block_len):
        u_t = u_blk[:, k, :]
        h = t_blk[:, k, :] * inv_k
        for _ in range(steps_per_token):
            m_neg = m_neg + h * (m_neg - m_neg * m_neg * m_neg + u_t)
            m_pos = m_pos + h * (m_pos - m_pos * m_pos * m_pos + u_t)
        hist_neg.append(m_neg)
        hist_pos.append(m_pos)
    end_neg = neutral_relax(m_neg, neutral_s)
    end_pos = neutral_relax(m_pos, neutral_s)
    return torch.stack(hist_neg, dim=1), torch.stack(hist_pos, dim=1), end_neg, end_pos


def _integrate_blocks_parallel(
    u_blk: torch.Tensor,
    t_blk: torch.Tensor,
    steps_per_token: int,
    neutral_s: float,
    recompute_blocks: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized block integration over (batch, J, B, d) with optional gradient checkpointing."""
    batch, j_len, block_len, dim = u_blk.shape
    u_flat = u_blk.reshape(batch * j_len, block_len, dim)
    t_flat = t_blk.reshape(batch * j_len, block_len, dim)
    if recompute_blocks and torch.is_grad_enabled() and (u_flat.requires_grad or t_flat.requires_grad):
        mn, mp, en, ep = checkpoint(
            _integrate_single_block,
            u_flat,
            t_flat,
            steps_per_token,
            neutral_s,
            use_reentrant=False,
        )
    else:
        mn, mp, en, ep = _integrate_single_block(u_flat, t_flat, steps_per_token, neutral_s)
    return (
        mn.reshape(batch, j_len, block_len, dim),
        mp.reshape(batch, j_len, block_len, dim),
        en.reshape(batch, j_len, dim),
        ep.reshape(batch, j_len, dim),
    )


class BlockPTDLayer(nn.Module):
    """Causal two-timescale Block PTD layer."""

    def __init__(
        self,
        d_model: int,
        *,
        block_size: int = 8,
        steps_per_token: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        neutral_s: float = 0.0,
        staggered_offsets: bool = False,
        offsets: torch.Tensor | None = None,
        use_orientation_bit: bool = False,
        recompute_blocks: bool = False,
        tau: float = 0.25,
    ) -> None:
        super().__init__()
        if block_size < 1 or steps_per_token < 1:
            raise ValueError("block_size and steps_per_token must be >= 1.")
        if neutral_s < 0.0 or tau <= 0.0:
            raise ValueError("Require neutral_s >= 0 and tau > 0.")
        self.d_model = d_model
        self.block_size = block_size
        self.steps_per_token = steps_per_token
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.u_max = float(u_max)
        self.neutral_s = float(neutral_s)
        self.use_orientation_bit = bool(use_orientation_bit)
        self.recompute_blocks = bool(recompute_blocks)
        self.tau = float(tau)

        self.front_end = CausalControlFrontEnd(
            d_model,
            conv_width=conv_width,
            t_min=t_min,
            t_max=t_max,
            u_max=u_max,
        )
        self.out_proj = nn.Linear(d_model, d_model)
        if use_orientation_bit:
            # Explicit learned discrete orientation bit applied per block boundary (page 7).
            self.proj_flip = nn.Linear(d_model, d_model)
        else:
            self.proj_flip = None

        if offsets is not None:
            off = offsets.to(dtype=torch.long).clone()
            if off.shape != (d_model,) or bool(((off < 0) | (off >= block_size)).any()):
                raise ValueError("offsets must have shape (d_model,) with entries in [0, block_size - 1].")
        elif staggered_offsets:
            off = torch.arange(d_model, dtype=torch.long) % block_size
        else:
            off = torch.zeros(d_model, dtype=torch.long)
        self.register_buffer("offsets", off, persistent=True)

    @property
    def max_h(self) -> float:
        return self.t_max / float(self.steps_per_token)

    @property
    def in_order_proof_regime(self) -> bool:
        return (self.u_max <= 2.0 + 1e-12) and (0.0 < self.max_h <= ORDER_PROOF_MAX_H + 1e-12)

    def _pad_and_block(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        flip_logit: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:
        """Apply per-channel left offsets and right identity padding to multiples of B."""
        batch, length, dim = u.shape
        off = self.offsets
        max_off = int(off.max().item()) if dim > 0 else 0
        total_raw = length + max_off
        j_len = (total_raw + self.block_size - 1) // self.block_size
        l_pad = j_len * self.block_size

        if max_off == 0 and l_pad == length:
            u_blk = u.reshape(batch, j_len, self.block_size, dim)
            t_blk = t.reshape(batch, j_len, self.block_size, dim)
            f_blk = None if flip_logit is None else flip_logit.reshape(batch, j_len, self.block_size, dim)
            return u_blk, t_blk, f_blk, j_len, l_pad

        # Shift each channel right by offsets[c] into a padded buffer with T=0 no-ops.
        u_buf = u.new_zeros(batch, l_pad, dim)
        t_buf = t.new_zeros(batch, l_pad, dim)
        f_buf = None if flip_logit is None else flip_logit.new_zeros(batch, l_pad, dim)
        idx = (torch.arange(length, device=u.device).unsqueeze(1) + off.unsqueeze(0))  # (L, D)
        idx = idx.unsqueeze(0).expand(batch, -1, -1)
        u_buf.scatter_(1, idx, u)
        t_buf.scatter_(1, idx, t)
        if f_buf is not None and flip_logit is not None:
            f_buf.scatter_(1, idx, flip_logit)
        return (
            u_buf.reshape(batch, j_len, self.block_size, dim),
            t_buf.reshape(batch, j_len, self.block_size, dim),
            None if f_buf is None else f_buf.reshape(batch, j_len, self.block_size, dim),
            j_len,
            l_pad,
        )

    def _unpad(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        """Undo per-channel left offsets: extract positions [offsets[c], offsets[c] + length)."""
        batch, _, dim = tensor.shape
        off = self.offsets
        if int(off.max().item()) == 0:
            return tensor[:, :length, :]
        idx = (torch.arange(length, device=tensor.device).unsqueeze(1) + off.unsqueeze(0))
        idx = idx.unsqueeze(0).expand(batch, -1, -1)
        return torch.gather(tensor, dim=1, index=idx)

    def _forward_single_segment(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        flip_logit: torch.Tensor | None,
        *,
        mode: Literal["soft", "hard", "ste"],
        scan_mode: Literal["tree", "last_write", "serial"],
        tau: float,
        init_sign: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        batch, length, dim = u.shape
        u_blk, t_blk, f_blk, j_len, l_pad = self._pad_and_block(u, t, flip_logit)
        mn, mp, end_neg, end_pos = _integrate_blocks_parallel(
            u_blk,
            t_blk,
            self.steps_per_token,
            self.neutral_s,
            self.recompute_blocks,
        )

        # Optional explicit learned orientation bit (one logit per block, taken at last real position or sum).
        flip_prob = None
        flip_hard = None
        if self.use_orientation_bit and f_blk is not None:
            blk_flip_logit = f_blk.mean(dim=2)  # (B, J, D)
            flip_prob = torch.sigmoid(blk_flip_logit / tau)
            flip_hard = (blk_flip_logit >= 0)
            if mode == "hard":
                end_neg = torch.where(flip_hard, -end_neg, end_neg)
                end_pos = torch.where(flip_hard, -end_pos, end_pos)
            elif mode == "ste":
                sg = torch.where(flip_hard, -torch.ones_like(blk_flip_logit), torch.ones_like(blk_flip_logit))
                sur = 1.0 - 2.0 * torch.sigmoid(blk_flip_logit)
                sign_mult = sg.detach() + (sur - sur.detach())
                end_neg = end_neg * sign_mult
                end_pos = end_pos * sign_mult

        s0 = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype) if init_sign is None else init_sign.to(u.dtype)
        diagnostics: dict = {
            "in_order_proof_regime": self.in_order_proof_regime,
            "max_h": self.max_h,
            "num_blocks": j_len,
            "end_neg": end_neg,
            "end_pos": end_pos,
        }

        if mode == "soft":
            q_neg = torch.sigmoid(end_neg / tau)
            q_pos = torch.sigmoid(end_pos / tau)
            if flip_prob is not None:
                # Flipping output sign swaps q -> 1 - q.
                q_neg = (1.0 - flip_prob) * q_neg + flip_prob * (1.0 - q_neg)
                q_pos = (1.0 - flip_prob) * q_pos + flip_prob * (1.0 - q_pos)
            a = q_pos - q_neg
            c = q_neg
            p0 = (s0 >= 0).to(u.dtype)
            if scan_mode == "serial":
                p_in = serial_exclusive_scan_affine(a, c, p0)
            elif scan_mode == "tree":
                p_in = blelloch_exclusive_scan_affine(a, c, p0)
            else:
                raise ValueError("last_write scan is defined for hard monotone maps only.")
            p_tok = p_in.unsqueeze(2).expand(batch, j_len, self.block_size, dim)
            m_sel_pad = ((1.0 - p_tok) * mn + p_tok * mp).reshape(batch, l_pad, dim)
            p_end = a[:, -1, :] * p_in[:, -1, :] + c[:, -1, :]
            diagnostics["p_in"] = p_in
            diagnostics["final_prob"] = p_end
        else:
            if mode == "hard":
                f_neg = sgn_pos(end_neg)
                f_pos = sgn_pos(end_pos)
            elif mode == "ste":
                f_neg = ste_sgn_pos(end_neg)
                f_pos = ste_sgn_pos(end_pos)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if scan_mode == "serial":
                s_in = serial_exclusive_scan_binary(f_neg, f_pos, s0)
            elif scan_mode == "tree":
                s_in = blelloch_exclusive_scan_binary(f_neg, f_pos, s0)
            elif scan_mode == "last_write":
                s_in = last_write_exclusive_scan_binary(f_neg, f_pos, s0)
            else:
                raise ValueError(f"Unknown scan_mode: {scan_mode}")

            s_tok = s_in.unsqueeze(2).expand(batch, j_len, self.block_size, dim)
            if mode == "ste":
                p_tok = 0.5 * (s_tok + 1.0)
                m_sel_pad = ((1.0 - p_tok) * mn + p_tok * mp).reshape(batch, l_pad, dim)
            else:
                m_sel_pad = torch.where(s_tok >= 0, mp, mn).reshape(batch, l_pad, dim)

            s_end = torch.where(s_in[:, -1, :] >= 0, f_pos[:, -1, :], f_neg[:, -1, :])
            diagnostics["s_in"] = s_in
            diagnostics["final_sign"] = s_end
            diagnostics["f_neg"] = f_neg
            diagnostics["f_pos"] = f_pos

        # Compute margin and map-type diagnostics (page 7 & 10).
        with torch.no_grad():
            abs_end = torch.cat([end_neg.abs(), end_pos.abs()], dim=1)
            fn_h = sgn_pos(end_neg)
            fp_h = sgn_pos(end_pos)
            set_neg = ((fn_h < 0) & (fp_h < 0)).float()
            hold = ((fn_h < 0) & (fp_h > 0)).float()
            set_pos = ((fn_h > 0) & (fp_h > 0)).float()
            flip_m = ((fn_h > 0) & (fp_h < 0)).float()
            is_const = (set_neg + set_pos)
            diagnostics["min_margin"] = float(abs_end.min().item())
            diagnostics["empirical_tail_sum"] = torch.exp(-abs_end / tau).sum(dim=1)  # (B, D)
            diagnostics["frac_set_neg"] = float(set_neg.mean().item())
            diagnostics["frac_hold"] = float(hold.mean().item())
            diagnostics["frac_set_pos"] = float(set_pos.mean().item())
            diagnostics["frac_flip"] = float(flip_m.mean().item())
            diagnostics["frac_constant_channels"] = float((is_const.mean(dim=(0, 1)) > 0.99).float().mean().item())
            # Unused channels: always hold across all blocks/batch.
            diagnostics["frac_unused_channels"] = float((hold.mean(dim=(0, 1)) > 0.99).float().mean().item())

        return self._unpad(m_sel_pad, length), diagnostics

    def forward_serial_reference(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        mode: Literal["hard", "soft"] = "hard",
        tau: float | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Exact token-by-token serial hard-reset reference (no block reshaping)."""
        tau_val = self.tau if tau is None else float(tau)
        u, t, r, _, _ = self.front_end(x, valid_mask=valid_mask, reset_mask=reset_mask)
        batch, length, dim = u.shape
        off = self.offsets
        inv_k = 1.0 / float(self.steps_per_token)
        if mode == "hard":
            m = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype)
            s = torch.full((batch, dim), -1.0, device=u.device, dtype=u.dtype)
            pos = off.unsqueeze(0).expand(batch, dim).clone()
            outs = []
            reads_before_reset = 0
            for tok in range(length):
                if reset_mask is not None:
                    rm = reset_mask[:, tok : tok + 1]
                    m = torch.where(rm, torch.full_like(m, -1.0), m)
                    s = torch.where(rm, torch.full_like(s, -1.0), s)
                    pos = torch.where(rm, off.unsqueeze(0).expand(batch, dim), pos)
                ut = u[:, tok, :]
                h = t[:, tok, :] * inv_k
                m_next = m
                for _ in range(self.steps_per_token):
                    m_next = m_next + h * (m_next - m_next * m_next * m_next + ut)
                if valid_mask is not None:
                    vm = valid_mask[:, tok : tok + 1]
                    m = torch.where(vm, m_next, m)
                else:
                    m = m_next
                outs.append(m)
                reads_before_reset += 1
                # Boundary triggers when (pos + 1) % B == 0 (for valid tokens only).
                is_valid = torch.ones((batch, dim), device=u.device, dtype=torch.bool) if valid_mask is None else valid_mask[:, tok : tok + 1].expand(batch, dim)
                pos_next = torch.where(is_valid, pos + 1, pos)
                at_boundary = is_valid & ((pos_next % self.block_size) == 0)
                if bool(at_boundary.any()):
                    m_rel = neutral_relax(m, self.neutral_s)
                    s_new = sgn_pos(m_rel)
                    s = torch.where(at_boundary, s_new, s)
                    m = torch.where(at_boundary, s_new, m)
                pos = torch.where(is_valid, pos_next % self.block_size, pos)
            m_seq = torch.stack(outs, dim=1)
            y = x + self.out_proj(r * m_seq)
            if valid_mask is not None:
                y = torch.where(valid_mask.unsqueeze(-1), y, x)
            return y, {"m_seq": m_seq, "final_m": m, "final_s": s, "final_pos": pos, "reads_before_reset": reads_before_reset}
        else:
            # Soft mode serial check only supported without mid-block reset for now.
            m_seq, diag = self._forward_single_segment(u, t, None, mode="soft", scan_mode="serial", tau=tau_val)
            y = x + self.out_proj(r * m_seq)
            return y, diag

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard", "ste"] = "soft",
        scan_mode: Literal["tree", "last_write", "serial"] = "tree",
        tau: float | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        tau_val = self.tau if tau is None else float(tau)
        u, t, r, z, _ = self.front_end(x, valid_mask=valid_mask, reset_mask=reset_mask)
        flip_logit = None if self.proj_flip is None else self.proj_flip(z)

        if reset_mask is None or not bool(reset_mask.any()):
            m_seq, diag = self._forward_single_segment(
                u, t, flip_logit, mode=mode, scan_mode=scan_mode, tau=tau_val
            )
            if valid_mask is not None:
                m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        else:
            # Exact document-boundary reset: segment each batch item independently.
            batch, length, dim = u.shape
            chunks_out = []
            diags = []
            for bi in range(batch):
                rm_b = reset_mask[bi].tolist()
                starts = [0] + [i for i in range(1, length) if rm_b[i]]
                ends = starts[1:] + [length]
                seg_outs = []
                for s_i, e_i in zip(starts, ends):
                    fb = None if flip_logit is None else flip_logit[bi : bi + 1, s_i:e_i, :]
                    ms, ds = self._forward_single_segment(
                        u[bi : bi + 1, s_i:e_i, :],
                        t[bi : bi + 1, s_i:e_i, :],
                        fb,
                        mode=mode,
                        scan_mode=scan_mode,
                        tau=tau_val,
                    )
                    seg_outs.append(ms)
                    diags.append(ds)
                cat_b = torch.cat(seg_outs, dim=1)
                if valid_mask is not None:
                    cat_b = torch.where(valid_mask[bi : bi + 1].unsqueeze(-1), cat_b, torch.zeros_like(cat_b))
                chunks_out.append(cat_b)
            m_seq = torch.cat(chunks_out, dim=0)
            diag = {"segments": len(diags), "min_margin": min(d["min_margin"] for d in diags)}

        y = x + self.out_proj(r * m_seq)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)
        if return_diagnostics:
            diag["m_seq"] = m_seq
            return y, diag
        return y

    def init_stream_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> dict:
        return {
            "conv_cache": self.front_end.conv.initial_cache(batch, device, dtype),
            "m": torch.full((batch, self.d_model), -1.0, device=device, dtype=dtype),
            "s": torch.full((batch, self.d_model), -1.0, device=device, dtype=dtype),
            "pos": self.offsets.unsqueeze(0).expand(batch, self.d_model).clone(),
        }

    def step(
        self,
        x_tok: torch.Tensor,
        state: dict,
        *,
        valid: torch.Tensor | None = None,
        reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Streaming single-token hard decode (single active trajectory only).

        x_tok: (batch, d_model)
        """
        if self.use_orientation_bit:
            raise NotImplementedError("Streaming single-token flip bit requires block-end buffering.")
        batch, dim = x_tok.shape
        x_in = x_tok.unsqueeze(1)
        vm = None if valid is None else valid.unsqueeze(1)
        rm = None if reset is None else reset.unsqueeze(1)
        u, t, r, _, new_cache = self.front_end(
            x_in,
            conv_cache=state["conv_cache"],
            valid_mask=vm,
            reset_mask=rm,
        )
        ut = u[:, 0, :]
        tt = t[:, 0, :]
        rt = r[:, 0, :]
        m = state["m"]
        s = state["s"]
        pos = state["pos"]
        if reset is not None and bool(reset.any()):
            rcol = reset.unsqueeze(-1)
            m = torch.where(rcol, torch.full_like(m, -1.0), m)
            s = torch.where(rcol, torch.full_like(s, -1.0), s)
            pos = torch.where(rcol, self.offsets.unsqueeze(0).expand(batch, dim), pos)

        inv_k = 1.0 / float(self.steps_per_token)
        h = tt * inv_k
        m_next = m
        for _ in range(self.steps_per_token):
            m_next = m_next + h * (m_next - m_next * m_next * m_next + ut)
        if valid is not None:
            vcol = valid.unsqueeze(-1)
            m_read = torch.where(vcol, m_next, m)
        else:
            vcol = torch.ones((batch, 1), device=x_tok.device, dtype=torch.bool)
            m_read = m_next

        y_tok = x_tok + self.out_proj(rt * m_read)
        if valid is not None:
            y_tok = torch.where(vcol, y_tok, x_tok)

        vmat = vcol.expand(batch, dim)
        pos_next = torch.where(vmat, pos + 1, pos)
        at_boundary = vmat & ((pos_next % self.block_size) == 0)
        if bool(at_boundary.any()):
            m_rel = neutral_relax(m_read, self.neutral_s)
            s_new = sgn_pos(m_rel)
            s_out = torch.where(at_boundary, s_new, s)
            m_out = torch.where(at_boundary, s_new, m_read)
        else:
            s_out = s
            m_out = m_read
        pos_out = torch.where(vmat, pos_next % self.block_size, pos)
        return y_tok, {"conv_cache": new_cache, "m": m_out, "s": s_out, "pos": pos_out}


class GatedFFN(nn.Module):
    def __init__(self, d_model: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = d_model * expansion
        self.norm = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, hidden)
        self.w_up = nn.Linear(d_model, hidden)
        self.w_down = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class SequenceBlock(nn.Module):
    """Wraps any causal mixer layer with the shared gated FFN residual."""

    def __init__(self, mixer: nn.Module, d_model: int, ffn_expansion: int = 2) -> None:
        super().__init__()
        self.mixer = mixer
        self.ffn = GatedFFN(d_model, expansion=ffn_expansion)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        y = self.mixer(x, **kwargs)
        if isinstance(y, tuple):
            y, aux = y
            return self.ffn(y), aux
        return self.ffn(y)


class CausalSequenceLM(nn.Module):
    """Minimal raw-token embedding + stacked mixer blocks + linear head.

    No fixed vocabulary bank, task parser, or graph solver.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        mixers: list[nn.Module],
        *,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([SequenceBlock(m, d_model, ffn_expansion=ffn_expansion) for m in mixers])
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        **mixer_kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict]]:
        h = self.embedding(token_ids)
        diags: list[dict] = []
        for blk in self.blocks:
            if return_diagnostics:
                h, d = blk(h, valid_mask=valid_mask, return_diagnostics=True, **mixer_kwargs)
                diags.append(d)
            else:
                h = blk(h, valid_mask=valid_mask, **mixer_kwargs)
        logits = self.head(self.final_norm(h))
        if return_diagnostics:
            return logits, diags
        return logits
