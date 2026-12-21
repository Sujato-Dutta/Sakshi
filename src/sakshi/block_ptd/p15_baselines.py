"""Parameter-matched P1.5 baselines including BMRU, CMRU, GRU, NFSM, and RoPE Transformer.

All mixer baselines share the exact same raw-token embedding, optional elapsed-time
input projection (when `dt_input_dim > 0`), `GatedFFN`, and output head, and expose
`carried_state_floats(seq_len)` for fair memory accounting.

Attribution note:
- MatchedBMRULayer, MatchedCMRULayer, and MatchedNFSMLayer are clean, self-contained
  local re-implementations inspired by the cited mechanisms (parallel bistable/cumulative
  updates and finite-state matrix scans), NOT verbatim third-party checkpoints.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from .baselines import _exclusive_scan_markov_mats, _exclusive_scan_q_hard
from .layer import (
    CausalControlFrontEnd,
    GatedFFN,
    RMSNorm,
    blelloch_exclusive_scan_affine,
    blelloch_exclusive_scan_binary,
    sgn_pos,
)


def _apply_dt_input(x: torch.Tensor, dt_proj: nn.Linear | None, dt_scale: torch.Tensor | None) -> torch.Tensor:
    if dt_proj is not None and dt_scale is not None:
        return x + dt_proj(dt_scale)
    return x


class MatchedBMRULayer(nn.Module):
    """Parameter-matched BMRU-inspired parallel bistable memory layer.

    Uses elementwise projections of the shared (u, T, r) controls (zero extra d x d
    matrices!) so total parameter count closely matches BlockPTDLayer.
    """

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        self.out_proj = nn.Linear(d_model, d_model)
        # Elementwise bistable/forget parameters (4*d params vs 2*d^2 before).
        self.decay_scale = nn.Parameter(torch.ones(d_model))
        self.decay_bias = nn.Parameter(torch.zeros(d_model))
        self.bistable_gain = nn.Parameter(torch.full((d_model,), 2.0))
        self.write_scale = nn.Parameter(torch.full((d_model,), 0.5))

    def carried_state_floats(self, seq_len: int) -> int:
        # conv cache (3*d) + live scalar state (d)
        return (self.front_end.conv.kernel_size - 1 + 1) * self.d_model

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        u, t, r, _, _ = self.front_end(x_in, valid_mask=valid_mask)
        if dt_scale is not None and self.dt_proj is None:
            t = t * dt_scale
        # Parallel associative linear recurrence + bistable tanh shaping.
        gate = torch.sigmoid(self.decay_scale * t + self.decay_bias)
        a = torch.exp(-F.softplus(self.decay_scale) * t * gate)
        c = (1.0 - a) * torch.tanh(self.write_scale * u)
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            a = torch.where(vm, a, torch.ones_like(a))
            c = torch.where(vm, c, torch.zeros_like(c))
        init = torch.full((x.shape[0], self.d_model), -1.0, device=x.device, dtype=x.dtype)
        m_prev = blelloch_exclusive_scan_affine(a, c, init)
        m = a * m_prev + c
        m_out = torch.tanh(F.softplus(self.bistable_gain) * m)
        if valid_mask is not None:
            m_out = torch.where(valid_mask.unsqueeze(-1), m_out, torch.zeros_like(m_out))
        y = x + self.out_proj(r * m_out)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class MatchedCMRULayer(nn.Module):
    """Parameter-matched CMRU-inspired cumulative/relaxed parallel recurrent layer.

    Combines a cumulative additive evidence channel (log-space/unbounded damped sum
    passed through a relaxed bistable squash) with elementwise gating from (u, T, r).
    Uses zero extra d x d matrices to stay parameter-matched to BlockPTDLayer.
    """

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        self.out_proj = nn.Linear(d_model, d_model)
        # Elementwise parameters for cumulative relaxed update (5*d params total).
        self.raw_forget = nn.Parameter(torch.full((d_model,), -0.5))
        self.raw_relax = nn.Parameter(torch.full((d_model,), 0.5))
        self.drive_gain = nn.Parameter(torch.ones(d_model))
        self.thresh = nn.Parameter(torch.zeros(d_model))
        self.sharp = nn.Parameter(torch.full((d_model,), 2.0))

    def carried_state_floats(self, seq_len: int) -> int:
        # conv cache + cumulative state + relaxed shadow (d + d)
        return (self.front_end.conv.kernel_size - 1 + 2) * self.d_model

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        u, t, r, _, _ = self.front_end(x_in, valid_mask=valid_mask)
        if dt_scale is not None and self.dt_proj is None:
            t = t * dt_scale
        # Cumulative evidence channel: c_t = a_t * c_{t-1} + dt * drive_gain * u_t.
        forget = F.softplus(self.raw_forget)
        a = torch.exp(-forget * t * (0.2 + 0.8 * r))
        ev = t * self.drive_gain * u
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            a = torch.where(vm, a, torch.ones_like(a))
            ev = torch.where(vm, ev, torch.zeros_like(ev))
        init = torch.zeros((x.shape[0], self.d_model), device=x.device, dtype=x.dtype)
        c_prev = blelloch_exclusive_scan_affine(a, ev, init)
        cum = a * c_prev + ev
        # Relaxed bistable readout combining cumulative trace and local retention.
        relax = torch.sigmoid(self.raw_relax)
        m_raw = torch.tanh(F.softplus(self.sharp) * (cum - self.thresh))
        m_out = (1.0 - relax) * torch.tanh(cum) + relax * m_raw
        if valid_mask is not None:
            m_out = torch.where(valid_mask.unsqueeze(-1), m_out, torch.zeros_like(m_out))
        y = x + self.out_proj(r * m_out)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class MatchedGRULayer(nn.Module):
    """Parameter-matched GRU sharing the identical front end (reduced inner width h_gru)."""

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 8,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.norm = RMSNorm(d_model)
        self.conv_width = conv_width
        self.conv = CausalControlFrontEnd(d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max).conv
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        # Feed conv output directly into compact GRU to match BlockPTD parameter budget!
        self.gru = nn.GRU(d_model, hidden_dim, batch_first=True)
        self.gate_proj = nn.Linear(d_model, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, d_model)

    def carried_state_floats(self, seq_len: int) -> int:
        return (self.conv_width - 1) * self.d_model + self.hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        z, _ = self.conv(self.norm(x_in), valid_mask=valid_mask)
        h0 = torch.zeros(1, x.shape[0], self.hidden_dim, device=x.device, dtype=x.dtype)
        m_seq, _ = self.gru(z, h0)
        r = torch.sigmoid(self.gate_proj(z))
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class MatchedNFSMLayer(nn.Module):
    """Parameter-matched Q-state learned finite-state machine parallel scan."""

    def __init__(
        self,
        d_model: int,
        *,
        num_states: int = 4,
        block_size: int = 4,
        conv_width: int = 4,
        t_min: float = 0.1,
        t_max: float = 0.6,
        u_max: float = 2.0,
        tau: float = 0.25,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_states = num_states
        self.block_size = block_size
        self.tau = float(tau)
        self.front_end = CausalControlFrontEnd(
            d_model, conv_width=conv_width, t_min=t_min, t_max=t_max, u_max=u_max
        )
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        self.proj_mat = nn.Linear(4, num_states * num_states)
        self.state_values = nn.Parameter(torch.linspace(-1.0, 1.0, num_states))
        self.out_proj = nn.Linear(d_model, d_model)

    def carried_state_floats(self, seq_len: int) -> int:
        # conv cache + ceil(log2 Q) bits (stored as Q dist in soft / 1 int in hard)
        return (self.front_end.conv.kernel_size - 1 + 1) * self.d_model

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard"] = "soft",
        tau: float | None = None,
        **_,
    ) -> torch.Tensor:
        tau_val = self.tau if tau is None else float(tau)
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        u, t, r, _, _ = self.front_end(x_in, valid_mask=valid_mask)
        if dt_scale is not None and self.dt_proj is None:
            t = t * dt_scale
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
        )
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

        state_val = (dist_in * self.state_values.view(1, 1, 1, q)).sum(dim=-1)
        state_tok = state_val.unsqueeze(2).expand(batch, j_len, self.block_size, dim).reshape(batch, l_pad, dim)[:, :length, :]
        m_seq = torch.tanh(state_tok + 0.5 * u * t)
        if valid_mask is not None:
            m_seq = torch.where(valid_mask.unsqueeze(-1), m_seq, torch.zeros_like(m_seq))
        y = x + self.out_proj(r * m_seq)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class RotaryCausalAttentionLayer(nn.Module):
    """Parameter-matched causal Rotary Positional Embedding (RoPE) self-attention."""

    def __init__(
        self,
        d_model: int,
        *,
        n_heads: int = 4,
        rope_base: float = 10000.0,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError("d_model must be divisible by n_heads with even head_dim for RoPE.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_base = float(rope_base)
        self.norm = RMSNorm(d_model)
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def carried_state_floats(self, seq_len: int) -> int:
        # Full causal KV cache: 2 * seq_len * d_model floats!
        return 2 * seq_len * self.d_model

    def _apply_rope(self, tensor: torch.Tensor) -> torch.Tensor:
        # tensor: (B, H, L, head_dim)
        seq_len = tensor.shape[2]
        pos = torch.arange(seq_len, device=tensor.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(pos, self.inv_freq)  # (L, head_dim/2)
        cos = torch.cos(freqs).to(tensor.dtype).view(1, 1, seq_len, -1)
        sin = torch.sin(freqs).to(tensor.dtype).view(1, 1, seq_len, -1)
        t1 = tensor[..., 0::2]
        t2 = tensor[..., 1::2]
        out1 = t1 * cos - t2 * sin
        out2 = t1 * sin + t2 * cos
        return torch.stack([out1, out2], dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **_,
    ) -> torch.Tensor:
        batch, length, dim = x.shape
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        h = self.norm(x_in)
        qkv = self.qkv(h).reshape(batch, length, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = self._apply_rope(q)
        k = self._apply_rope(k)

        # Causal attention (plus key validity masking if padded).
        if valid_mask is not None and not bool(valid_mask.all()):
            # Mask future positions AND invalid keys; keep diagonal self-attention valid to avoid NaNs on pad rows.
            causal = torch.tril(torch.ones(length, length, device=x.device, dtype=torch.bool))
            key_ok = valid_mask.view(batch, 1, 1, length)
            eye = torch.eye(length, device=x.device, dtype=torch.bool).view(1, 1, length, length)
            allow = (causal.view(1, 1, length, length) & key_ok) | eye
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).reshape(batch, length, dim)
        y = x + self.out_proj(attn_out)
        return torch.where(valid_mask.unsqueeze(-1), y, x) if valid_mask is not None else y


class DTInputMixerAdapter(nn.Module):
    """Adds an identical linear `dt_scale` projection ahead of any mixer lacking one."""

    def __init__(self, inner: nn.Module, d_model: int, dt_input_dim: int = 1) -> None:
        super().__init__()
        self.inner = inner
        self.d_model = d_model
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if dt_input_dim > 0 else None

    def carried_state_floats(self, seq_len: int) -> int:
        if hasattr(self.inner, "carried_state_floats"):
            return int(self.inner.carried_state_floats(seq_len))
        # Default for BlockPTD / ContinuousPTD / SaturatingAccumulator / LearnedTwoState:
        conv_k = self.inner.front_end.conv.kernel_size if hasattr(self.inner, "front_end") else 1
        return (conv_k - 1 + 1) * self.d_model

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        x_in = _apply_dt_input(x, self.dt_proj, dt_scale)
        return self.inner(x_in, valid_mask=valid_mask, **kwargs)


class MatchedWrapperLM(nn.Module):
    """Raw-token CausalSequenceLM supporting optional public elapsed-time scalar `dt_scale`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        mixer: nn.Module,
        *,
        ffn_expansion: int = 2,
        dt_input_dim: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.mixer = mixer
        self.ffn = GatedFFN(d_model, expansion=ffn_expansion)
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.dt_input_dim = dt_input_dim

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        return_state: bool = False,
        **mixer_kwargs,
    ):
        h = self.embedding(token_ids)
        if return_state:
            result = self.mixer(h, dt_scale=dt_scale, valid_mask=valid_mask, return_state=True,
                                return_diagnostics=return_diagnostics, **mixer_kwargs)
            if not isinstance(result, tuple) or len(result) != (3 if return_diagnostics else 2):
                raise TypeError("Mixer does not implement the requested recurrent state interface")
            output, *metadata = result
            return self.head(self.final_norm(self.ffn(output))), *metadata
        if return_diagnostics:
            out = self.mixer(h, dt_scale=dt_scale, valid_mask=valid_mask, return_diagnostics=True, **mixer_kwargs)
            if isinstance(out, tuple):
                h, diag = out
            else:
                h, diag = out, {}
            h = self.ffn(h)
            return self.head(self.final_norm(h)), diag
        out = self.mixer(h, dt_scale=dt_scale, valid_mask=valid_mask, **mixer_kwargs)
        if isinstance(out, tuple):
            h = out[0]
        else:
            h = out
        h = self.ffn(h)
        return self.head(self.final_norm(h))
