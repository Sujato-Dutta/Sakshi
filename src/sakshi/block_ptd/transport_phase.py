"""PTD: Transportable Phase Memory (TPM) — P1.9 architecture & exact 5-tuple semigroup.

Dual-state memory per channel:
    s_t = (e_t, m_t) in [-1, 1] x {-1, +1}
At step t with routing map pi_t: {0..d-1} -> {0..d-1}, rate lambda_t >= 0, duration dt_t >= 0,
bounded drive u_t in [-1, 1], and hysteresis thresholds theta_t^- < theta_t^+:
    e~_t[i] = e_{t-1}[pi_t(i)],     m~_t[i] = m_{t-1}[pi_t(i)]
    a_t[i]  = exp(-lambda_t[i] * dt_t[i])
    e_t[i]  = a_t[i] * e~_t[i] + (1 - a_t[i]) * u_t[i]
    m_t[i]  = +1 if e_t[i] >= theta_t^+[i] else (-1 if e_t[i] < theta_t^-[i] else m~_t[i])

Exact associative segment summary (closed 5-tuple semigroup):
    Summary S = (pi, a, b, L, H) per channel i:
      e_S[i] = a[i] * e_in[pi[i]] + b[i]
      m_S[i] = +1 if e_in[pi[i]] >= H[i] (when m_in = -1) or >= L[i] (when m_in = +1), else -1
    Composition S_2 o S_1 (run S_1 then S_2), for output channel i with j = pi_2[i]:
      pi_21[i] = pi_1[j]
      a_21[i]  = a_2[i] * a_1[j]
      b_21[i]  = a_2[i] * b_1[j] + b_2[i]
      L_tilde  = (L_2[i] - b_1[j]) / a_1[j]   (exact +/-inf limit when a_1[j] == 0)
      H_tilde  = (H_2[i] - b_1[j]) / a_1[j]
      L_21[i]  = clamp(L_1[j], min=L_tilde, max=H_tilde)
      H_21[i]  = clamp(H_1[j], min=L_tilde, max=H_tilde)
    Exact identity: (arange(d), 1, 0, -inf, +inf).
    Note: holds for ANY single-source routing map pi_t (permutations, copies, overwrites),
    with O(d) sequential state, O(log L) scan depth, O(L d) scan work, and zero ODE substeps.

Subdivision timing-consistency note:
    The evidence update (a, b) is strictly exact under arbitrary subdivision of constant-control
    intervals. The discrete-endpoint hysteresis rule m_t can differ from continuous-time
    hysteresis when a single step starts below theta^- and ends inside [theta^-, theta^+)
    (under subdivision, an intermediate point below theta^- commits -1 before entering the band).
    Both behaviors are verified explicitly in tests/test_transport_phase.py.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from .layer import RMSNorm, CausalDepthwiseConv, blelloch_exclusive_scan_affine


def _pullback_threshold(thresh: torch.Tensor, b1: torch.Tensor, a1: torch.Tensor) -> torch.Tensor:
    """Safely compute (thresh - b1) / a1 including exact a1 == 0 and +/-inf limits (zero NaNs)."""
    diff = thresh - b1
    pos_zero = a1 > 0.0
    safe_a = torch.where(pos_zero, a1, torch.ones_like(a1))
    quot = diff / safe_a
    # When a1 == 0: if b1 > thresh (diff < 0), e_1 > thresh for all x => -inf;
    # if b1 == thresh (diff == 0): +inf (for strict >=? Note H checks >=, L checks >=;
    # for L: b1 >= thresh => -inf, else +inf. Here handle diff <= 0 as -inf, diff > 0 as +inf safely
    # matching the rare exact-zero measure boundary).
    lim = torch.where(diff > 0.0, torch.full_like(diff, float("inf")), torch.full_like(diff, float("-inf")))
    # Preserve +/-inf thresh directly when a1 > 0.
    is_inf = torch.isinf(thresh)
    return torch.where(pos_zero, torch.where(is_inf, thresh, quot), lim)


def compose_tpm_summaries(
    s1: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    s2: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Associative composition s2 o s1 (apply s1 first, then s2).

    Each tensor has shape (batch, len, d); pi is int64, (a, b, L, H) are float.
    """
    pi1, a1, b1, l1, h1 = s1
    pi2, a2, b2, l2, h2 = s2

    # Gather s1's entries at intermediate channel j = pi2[i].
    pi1_j = torch.gather(pi1, dim=-1, index=pi2)
    a1_j = torch.gather(a1, dim=-1, index=pi2)
    b1_j = torch.gather(b1, dim=-1, index=pi2)
    l1_j = torch.gather(l1, dim=-1, index=pi2)
    h1_j = torch.gather(h1, dim=-1, index=pi2)

    a21 = a2 * a1_j
    b21 = a2 * b1_j + b2
    l_tilde = _pullback_threshold(l2, b1_j, a1_j)
    h_tilde = _pullback_threshold(h2, b1_j, a1_j)
    # Note: torch.clamp handles min == max == +-inf cleanly without NaNs!
    l21 = torch.maximum(l_tilde, torch.minimum(h_tilde, l1_j))
    h21 = torch.maximum(l_tilde, torch.minimum(h_tilde, h1_j))
    return (pi1_j, a21, b21, l21, h21)


def step_to_summary(
    pi: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    theta_lo: torch.Tensor,
    theta_hi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert single-step parameters (pi, a, b, theta^-, theta^+) into 5-tuple summary."""
    l_step = _pullback_threshold(theta_lo, b, a)
    h_step = _pullback_threshold(theta_hi, b, a)
    # Ensure exact invariant L <= H even under float rounding.
    h_step = torch.maximum(l_step, h_step)
    return (pi, a, b, l_step, h_step)


def apply_tpm_summary(
    summary: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    e0: torch.Tensor,
    m0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply segment summary (B, L, d) to initial states e0, m0: (B, d)."""
    pi, a, b, l_thr, h_thr = summary
    seq_len = pi.shape[1]
    e_src = torch.gather(e0.unsqueeze(1).expand(-1, seq_len, -1), dim=-1, index=pi)
    m_src = torch.gather(m0.unsqueeze(1).expand(-1, seq_len, -1), dim=-1, index=pi)
    e_out = a * e_src + b
    # m_out = +1 iff (m_src >= 0 and e_src >= L) or (m_src < 0 and e_src >= H), else -1.
    thr = torch.where(m_src >= 0, l_thr, h_thr)
    m_out = torch.where(e_src >= thr, torch.ones_like(e_out), -torch.ones_like(e_out))
    return e_out, m_out


def blelloch_inclusive_scan_tpm(
    steps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Work-efficient Blelloch inclusive prefix scan over 5-tuple TPM summaries.

    Returns prefix summaries S_{0..t} for every t in 0..L-1 (exact O(L d) work, O(log L) depth).
    """
    pi, a, b, l_thr, h_thr = steps
    batch, length, dim = pi.shape
    if length <= 1:
        return steps

    p2 = 1 << (length - 1).bit_length()
    if p2 > length:
        pad_len = p2 - length
        id_pi = torch.arange(dim, device=pi.device, dtype=pi.dtype).view(1, 1, dim).expand(batch, pad_len, dim)
        id_a = torch.ones((batch, pad_len, dim), device=a.device, dtype=a.dtype)
        id_b = torch.zeros((batch, pad_len, dim), device=b.device, dtype=b.dtype)
        id_l = torch.full((batch, pad_len, dim), float("-inf"), device=l_thr.device, dtype=l_thr.dtype)
        id_h = torch.full((batch, pad_len, dim), float("inf"), device=h_thr.device, dtype=h_thr.dtype)
        cur = (
            torch.cat([pi, id_pi], dim=1),
            torch.cat([a, id_a], dim=1),
            torch.cat([b, id_b], dim=1),
            torch.cat([l_thr, id_l], dim=1),
            torch.cat([h_thr, id_h], dim=1),
        )
    else:
        cur = steps

    levels = p2.bit_length() - 1
    tree = [cur]
    for _ in range(levels):
        prev = tree[-1]
        left = tuple(t[:, 0::2, :] for t in prev)
        right = tuple(t[:, 1::2, :] for t in prev)
        tree.append(compose_tpm_summaries(left, right))

    # Down-sweep to compute exclusive prefix, then compose with original step for inclusive prefix!
    pref = (
        torch.arange(dim, device=pi.device, dtype=pi.dtype).view(1, 1, dim).expand(batch, 1, dim),
        torch.ones((batch, 1, dim), device=a.device, dtype=a.dtype),
        torch.zeros((batch, 1, dim), device=b.device, dtype=b.dtype),
        torch.full((batch, 1, dim), float("-inf"), device=l_thr.device, dtype=l_thr.dtype),
        torch.full((batch, 1, dim), float("inf"), device=h_thr.device, dtype=h_thr.dtype),
    )
    for lvl in range(levels - 1, -1, -1):
        left = tuple(t[:, 0::2, :] for t in tree[lvl])
        right_pref = compose_tpm_summaries(pref, left)
        pref = tuple(torch.stack([p, rp], dim=2).reshape(batch, -1, dim) for p, rp in zip(pref, right_pref))

    excl = tuple(t[:, :length, :] for t in pref)
    return compose_tpm_summaries(excl, steps)


def serial_tpm_reference(
    pi: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    theta_lo: torch.Tensor,
    theta_hi: torch.Tensor,
    e0: torch.Tensor,
    m0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential dual-state TPM reference execution."""
    _, length, _ = pi.shape
    e = e0.clone()
    m = m0.clone()
    es, ms = [], []
    for t in range(length):
        pt = pi[:, t, :]
        e_tilde = torch.gather(e, dim=-1, index=pt)
        m_tilde = torch.gather(m, dim=-1, index=pt)
        e = a[:, t, :] * e_tilde + b[:, t, :]
        m = torch.where(
            e >= theta_hi[:, t, :],
            torch.ones_like(m),
            torch.where(e < theta_lo[:, t, :], -torch.ones_like(m), m_tilde),
        )
        es.append(e)
        ms.append(m)
    return torch.stack(es, dim=1), torch.stack(ms, dim=1)


def _make_fixed_perm_bank(d_model: int, n_perms: int = 8) -> torch.Tensor:
    """Deterministic bank of bijective permutations covering identity, shifts, swaps, flips."""
    perms: list[list[int]] = []
    idx = list(range(d_model))
    perms.append(idx)  # 0: identity
    if d_model >= 2:
        perms.append([(i ^ 1) for i in idx])  # 1: pairwise swap (0<->1, 2<->3, ...)
        perms.append([((i - 1) % d_model) for i in idx])  # 2: cyclic right shift
        perms.append([((i + 1) % d_model) for i in idx])  # 3: cyclic left shift
        perms.append([((i + d_model // 2) % d_model) for i in idx])  # 4: half swap
        perms.append(list(reversed(idx)))  # 5: reverse
        odd = idx[:]
        for i in range(1, d_model - 1, 2):
            odd[i], odd[i + 1] = odd[i + 1], odd[i]
        perms.append(odd)  # 6: staggered odd swap
        perms.append([((i + 2) % d_model) for i in idx])  # 7: shift by 2
    while len(perms) < n_perms:
        k = len(perms)
        perms.append([((i + k) % d_model) for i in idx])
    return torch.tensor(perms[:n_perms], dtype=torch.long)  # (K, d)


def _soft_scan_affine_mat(a_mat: torch.Tensor, b_vec: torch.Tensor, init_vec: torch.Tensor) -> torch.Tensor:
    """Exact O(log L) associative parallel scan for vector affine recurrence s_t = A_t s_{t-1} + b_t.

    a_mat: (B, L, d, d), b_vec: (B, L, d), init_vec: (B, d).
    Returns s_0, ..., s_{L-1} of shape (B, L, d).
    Note: used strictly in soft differentiable training; hard eval uses exact O(Ld) 5-tuple semigroup!
    """
    batch, length, dim, _ = a_mat.shape
    if length == 1:
        return torch.matmul(a_mat[:, 0], init_vec.unsqueeze(-1)).squeeze(-1).unsqueeze(1) + b_vec

    p2 = 1 << (length - 1).bit_length()
    if p2 > length:
        pad_l = p2 - length
        eye = torch.eye(dim, device=a_mat.device, dtype=a_mat.dtype).view(1, 1, dim, dim).expand(batch, pad_l, dim, dim)
        z = torch.zeros((batch, pad_l, dim), device=b_vec.device, dtype=b_vec.dtype)
        aa = torch.cat([a_mat, eye], dim=1)
        bb = torch.cat([b_vec, z], dim=1)
    else:
        aa, bb = a_mat, b_vec

    levels = p2.bit_length() - 1
    tree_a = [aa]
    tree_b = [bb]
    for _ in range(levels):
        pa, pb = tree_a[-1], tree_b[-1]
        a_l, a_r = pa[:, 0::2], pa[:, 1::2]
        b_l, b_r = pb[:, 0::2], pb[:, 1::2]
        # Compose (A_l, b_l) then (A_r, b_r): A_r @ A_l, A_r @ b_l + b_r.
        tree_a.append(torch.matmul(a_r, a_l))
        tree_b.append(torch.matmul(a_r, b_l.unsqueeze(-1)).squeeze(-1) + b_r)

    pref_a = torch.eye(dim, device=a_mat.device, dtype=a_mat.dtype).view(1, 1, dim, dim).expand(batch, 1, dim, dim).clone()
    pref_b = torch.zeros((batch, 1, dim), device=b_vec.device, dtype=b_vec.dtype)
    for lvl in range(levels - 1, -1, -1):
        al = tree_a[lvl][:, 0::2]
        bl = tree_b[lvl][:, 0::2]
        ra = torch.matmul(al, pref_a)
        rb = torch.matmul(al, pref_b.unsqueeze(-1)).squeeze(-1) + bl
        pref_a = torch.stack([pref_a, ra], dim=2).reshape(batch, -1, dim, dim)
        pref_b = torch.stack([pref_b, rb], dim=2).reshape(batch, -1, dim)

    # Exclusive prefix composed with single step -> inclusive prefix applied to init_vec.
    ex_a = pref_a[:, :length]
    ex_b = pref_b[:, :length]
    in_a = torch.matmul(a_mat, ex_a)
    in_b = torch.matmul(a_mat, ex_b.unsqueeze(-1)).squeeze(-1) + b_vec
    return torch.matmul(in_a, init_vec.view(batch, 1, dim, 1)).squeeze(-1) + in_b


class TransportablePhaseMemoryLayer(nn.Module):
    """Learnable PTD: Transportable Phase Memory layer (P1.9).

    Supports clean single-switch ablations (P1.9-C):
      - use_commit=False     (no hysteretic m_t; reads continuous evidence e_t only)
      - use_transport=False  (P_t = I; no cross-channel transport)
      - use_evidence=False   (a_t = 0; no persistent intermediate evidence across steps)
    Routing mode:
      - Convex combination of K_perm bijective permutations (`perm_bank`) for exact
        doubly-stochastic soft training; exact argmax bijection at hard eval via the
        O(L d) 5-tuple semigroup scan.
    """

    def __init__(
        self,
        d_model: int,
        *,
        conv_width: int = 4,
        n_perms: int = 8,
        use_commit: bool = True,
        use_transport: bool = True,
        use_evidence: bool = True,
        dt_input_dim: int = 1,
        dt_mode: Literal["additive", "multiplicative"] = "multiplicative",
        tau_m: float = 0.25,
        tau_p: float = 0.35,
        ste_route: bool = False,
        lambda_max: float = 4.0,
        delta_min: float = 0.15,
        delta_max: float = 1.2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_commit = bool(use_commit)
        self.use_transport = bool(use_transport)
        self.use_evidence = bool(use_evidence)
        self.ste_route = bool(ste_route)
        self.dt_mode = dt_mode
        self.tau_m = float(tau_m)
        self.tau_p = float(tau_p)
        self.lambda_max = float(lambda_max)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.n_perms = n_perms

        self.norm = RMSNorm(d_model)
        self.conv = CausalDepthwiseConv(d_model, kernel_size=conv_width)
        self.dt_proj = nn.Linear(dt_input_dim, d_model, bias=False) if (dt_input_dim > 0 and dt_mode == "additive") else None

        # Projections sized cleanly to match GRU / BMRU / BlockPTD parameter budget!
        # u (d), lam (d), r (d) => 3*d^2 + compact router (d -> n_perms) + compact shared threshold head!
        self.proj_u = nn.Linear(d_model, d_model)
        self.proj_lam = nn.Linear(d_model, d_model)
        self.proj_r = nn.Linear(d_model, d_model)
        # Compact threshold control: (u, lam, z_mean) -> (center, gap), OR per-channel learned base + input bias!
        self.thr_center = nn.Parameter(torch.zeros(d_model))
        self.thr_raw_gap = nn.Parameter(torch.zeros(d_model))
        self.thr_in = nn.Linear(d_model, 2, bias=True)
        # Routing over bank of K_perm bijective permutations (tiny: d * K_perm params!).
        if use_transport:
            self.proj_perm = nn.Linear(d_model, n_perms)
            self.register_buffer("perm_bank", _make_fixed_perm_bank(d_model, n_perms))
            # Build (K, d, d) permutation matrices once for fast soft routing.
            p_mats = torch.zeros(n_perms, d_model, d_model, dtype=torch.float32)
            for k in range(n_perms):
                for i in range(d_model):
                    p_mats[k, i, int(self.perm_bank[k, i].item())] = 1.0
            self.register_buffer("perm_mats", p_mats)
        else:
            self.proj_perm = None
            self.perm_bank = None
            self.perm_mats = None

        # Dual-state readout: mix continuous evidence e_t and committed memory m_t with learned per-channel weight!
        self.read_alpha = nn.Parameter(torch.full((d_model,), 0.5))
        self.out_proj = nn.Linear(d_model, d_model)

        with torch.no_grad():
            # Gentle initial decay so evidence persists across several tokens!
            nn.init.constant_(self.proj_lam.bias, -1.2)
            if self.proj_perm is not None:
                nn.init.normal_(self.proj_perm.weight, std=0.02)
                nn.init.zeros_(self.proj_perm.bias)
                # Gated-identity routing parameterization: logit[0] controls the non-identity
                # routing gate g_t = sigmoid(logit[0]); bias=-1.5 => ~82% identity at step 0
                # regardless of n_perms, preventing early scrambling without freezing gradients!
                self.proj_perm.bias[0] = -1.5

    def carried_state_floats(self, seq_len: int) -> int:
        # conv cache + continuous e (d) + committed m (d) = O(d)!
        return (self.conv.kernel_size - 1 + 2) * self.d_model

    def _controls(
        self,
        x: torch.Tensor,
        dt_scale: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        tau_p: float,
    ):
        x_in = x + self.dt_proj(dt_scale) if (self.dt_proj is not None and dt_scale is not None) else x
        z, _ = self.conv(self.norm(x_in), valid_mask=valid_mask)
        u = torch.tanh(self.proj_u(z))  # [-1, 1]
        lam = self.lambda_max * torch.sigmoid(self.proj_lam(z))  # [0, lambda_max]
        r = torch.sigmoid(self.proj_r(z))
        dt = dt_scale.clamp_min(0.0) if (self.dt_mode == "multiplicative" and dt_scale is not None) else torch.ones_like(u[..., :1])
        if self.use_evidence:
            a = torch.exp(-lam * dt)  # (0, 1] exact continuous-time solution!
        else:
            a = torch.zeros_like(u)   # ablation: NO persistent intermediate evidence!
        b = (1.0 - a) * u

        # Hysteresis thresholds theta^- < theta^+.
        in_cg = self.thr_in(z)  # (B, L, 2)
        center = 0.5 * torch.tanh(self.thr_center.view(1, 1, -1) + 0.5 * in_cg[..., 0:1])
        gap = self.delta_min + (self.delta_max - self.delta_min) * torch.sigmoid(self.thr_raw_gap.view(1, 1, -1) + in_cg[..., 1:2])
        theta_lo = center - 0.5 * gap
        theta_hi = center + 0.5 * gap

        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            a = torch.where(vm, a, torch.ones_like(a))
            b = torch.where(vm, b, torch.zeros_like(b))
            theta_lo = torch.where(vm, theta_lo, torch.full_like(theta_lo, -1e6))
            theta_hi = torch.where(vm, theta_hi, torch.full_like(theta_hi, 1e6))

        if self.use_transport and self.proj_perm is not None:
            p_logits = self.proj_perm(z)  # (B, L, K)
            # Slot 0 = non-identity routing gate g_t; slots 1..K-1 = non-identity permutation weights.
            # Strictly convex combination over the exact K bijections {I, P_1, ..., P_{K-1}}!
            g_route = torch.sigmoid(p_logits[..., :1] / max(tau_p, 1e-4))
            if self.n_perms > 1:
                q_other = F.softmax(p_logits[..., 1:] / max(tau_p, 1e-4), dim=-1)
                p_w = torch.cat([1.0 - g_route, g_route * q_other], dim=-1)
                # Hard eval chooses identity when g_route < 0.5, else argmax non-identity perm!
                other_id = p_logits[..., 1:].argmax(dim=-1) + 1
                perm_id = torch.where(g_route.squeeze(-1) >= 0.5, other_id, torch.zeros_like(other_id))
            else:
                p_w = torch.ones_like(p_logits)
                perm_id = torch.zeros(p_logits.shape[:-1], device=p_logits.device, dtype=torch.long)
            if valid_mask is not None:
                # Padded tokens use identity permutation index 0!
                perm_id = torch.where(valid_mask, perm_id, torch.zeros_like(perm_id))
        else:
            p_w = None
            perm_id = None
        return u, a, b, r, theta_lo, theta_hi, p_w, perm_id

    def forward(
        self,
        x: torch.Tensor,
        *,
        dt_scale: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        mode: Literal["soft", "hard"] = "soft",
        tau: float | None = None,
        tau_p: float | None = None,
        return_diagnostics: bool = False,
        **_,
    ):
        tau_m_val = self.tau_m if tau is None else float(tau)
        tau_p_val = self.tau_p if tau_p is None else float(tau_p)
        batch, length, dim = x.shape
        _, a, b, r, theta_lo, theta_hi, p_w, perm_id = self._controls(x, dt_scale, valid_mask, tau_p_val)

        e0 = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        m0 = -torch.ones(batch, dim, device=x.device, dtype=x.dtype)

        if mode == "hard":
            # Exact O(Ld) work, O(log L) depth 5-tuple semigroup scan!
            if self.use_transport and perm_id is not None:
                pi = self.perm_bank[perm_id]  # (B, L, d)
            else:
                pi = torch.arange(dim, device=x.device, dtype=torch.long).view(1, 1, dim).expand(batch, length, dim)
            if self.use_commit:
                step_s = step_to_summary(pi, a, b, theta_lo, theta_hi)
            else:
                step_s = step_to_summary(pi, a, b, torch.full_like(theta_lo, -1e9), torch.full_like(theta_hi, 1e9))
            pref_s = blelloch_inclusive_scan_tpm(step_s)
            e_seq, m_seq = apply_tpm_summary(pref_s, e0, m0)
        else:
            if not self.use_transport:
                # Exact O(L d) work, O(log L) depth diagonal fast path when P_t = I (zero matrix matmul!).
                e_prev = blelloch_exclusive_scan_affine(a, b, e0)
                e_seq = a * e_prev + b
                if self.use_commit:
                    w_pos = torch.sigmoid((e_seq - theta_hi) / max(tau_m_val, 1e-4))
                    s_neg = torch.sigmoid((theta_lo - e_seq) / max(tau_m_val, 1e-4))
                    w_neg = (1.0 - w_pos) * s_neg
                    w_hold = (1.0 - w_pos) * (1.0 - s_neg)
                    if valid_mask is not None:
                        vm = valid_mask.unsqueeze(-1)
                        w_pos = torch.where(vm, w_pos, torch.zeros_like(w_pos))
                        w_neg = torch.where(vm, w_neg, torch.zeros_like(w_neg))
                        w_hold = torch.where(vm, w_hold, torch.ones_like(w_hold))
                    b_m = w_pos - w_neg
                    m_prev = blelloch_exclusive_scan_affine(w_hold, b_m, m0)
                    m_seq = w_hold * m_prev + b_m
                else:
                    m_seq = torch.zeros_like(e_seq)
            else:
                # Exact parallel differentiable two-stage affine matrix scan!
                if p_w is not None:
                    p_use = p_w
                    if self.ste_route and perm_id is not None:
                        p_hard = F.one_hot(perm_id, num_classes=self.n_perms).to(dtype=p_w.dtype)
                        p_use = p_hard.detach() + (p_w - p_w.detach())
                    pm = self.perm_mats.to(device=x.device, dtype=x.dtype)
                    p_mat = torch.einsum("blk,kij->blij", p_use, pm)
                    if valid_mask is not None:
                        eye = torch.eye(dim, device=x.device, dtype=x.dtype).view(1, 1, dim, dim)
                        p_mat = torch.where(valid_mask.view(batch, length, 1, 1), p_mat, eye)
                else:
                    p_mat = torch.eye(dim, device=x.device, dtype=x.dtype).view(1, 1, dim, dim).expand(batch, length, dim, dim)

                # Stage 1: continuous evidence e_t = (diag(a_t) P_t) e_{t-1} + b_t
                a_e = a.unsqueeze(-1) * p_mat
                e_seq = _soft_scan_affine_mat(a_e, b, e0)

                # Stage 2: smooth hysteretic commitment m_t = (diag(w_hold) P_t) m_{t-1} + (w_pos - w_neg)
                if self.use_commit:
                    w_pos = torch.sigmoid((e_seq - theta_hi) / max(tau_m_val, 1e-4))
                    s_neg = torch.sigmoid((theta_lo - e_seq) / max(tau_m_val, 1e-4))
                    w_neg = (1.0 - w_pos) * s_neg
                    w_hold = (1.0 - w_pos) * (1.0 - s_neg)
                    if valid_mask is not None:
                        vm = valid_mask.unsqueeze(-1)
                        w_pos = torch.where(vm, w_pos, torch.zeros_like(w_pos))
                        w_neg = torch.where(vm, w_neg, torch.zeros_like(w_neg))
                        w_hold = torch.where(vm, w_hold, torch.ones_like(w_hold))
                    a_m = w_hold.unsqueeze(-1) * p_mat
                    b_m = w_pos - w_neg
                    m_seq = _soft_scan_affine_mat(a_m, b_m, m0)
                else:
                    m_seq = torch.zeros_like(e_seq)

        # Dual-state readout (respects commit ablation!).
        if self.use_commit:
            mix = torch.sigmoid(self.read_alpha).view(1, 1, -1)
            mem = mix * m_seq + (1.0 - mix) * e_seq
        else:
            mem = e_seq

        if valid_mask is not None:
            mem = torch.where(valid_mask.unsqueeze(-1), mem, torch.zeros_like(mem))
        y = x + self.out_proj(r * mem)
        if valid_mask is not None:
            y = torch.where(valid_mask.unsqueeze(-1), y, x)

        if return_diagnostics:
            with torch.no_grad():
                if valid_mask is not None:
                    vm = valid_mask.unsqueeze(-1).expand_as(a)
                    a_mean = float(a[vm].mean().item()) if vm.any() else 0.0
                    gap_mean = float((theta_hi - theta_lo)[vm].mean().item()) if vm.any() else 0.0
                    m_abs = float(m_seq[vm].abs().mean().item()) if vm.any() else 0.0
                    e_abs = float(e_seq[vm].abs().mean().item()) if vm.any() else 0.0
                    ni_perm = float((perm_id[valid_mask] != 0).float().mean().item()) if (perm_id is not None and valid_mask.any()) else 0.0
                else:
                    a_mean = float(a.mean().item())
                    gap_mean = float((theta_hi - theta_lo).mean().item())
                    m_abs = float(m_seq.abs().mean().item())
                    e_abs = float(e_seq.abs().mean().item())
                    ni_perm = float((perm_id != 0).float().mean().item()) if perm_id is not None else 0.0
                diag = {
                    "a_mean": a_mean,
                    "gap_mean": gap_mean,
                    "m_abs_mean": m_abs,
                    "e_abs_mean": e_abs,
                    "non_id_perm_frac": ni_perm,
                    "read_commit_weight": float(torch.sigmoid(self.read_alpha).mean().item()),
                }
            return y, diag
        return y
