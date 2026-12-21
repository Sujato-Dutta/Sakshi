"""P1.9 Transportable Phase Memory (TPM) Experiment Suite (laptop CPU, 3 workers).

Covers:
  - P1.9-C: Single-switch ablations (tpm_full, tpm_no_commit, tpm_no_transport, tpm_no_evidence)
  - P1.9-D: Discriminating task `role_swap_evidence` (unfinished evidence across SWAPs,
            delayed completion, contradictory rumor spikes, irregular clocks, length x1..x16)
            plus all 5 P1.5 primary tasks (cw=1 on dwell/clock!).
  - P1.9-E: Parameter-matched benchmark vs gru, bmru_mul_dt, cmru_mul_dt, nfsm_4,
            minmax_rnc, deltaproduct, and ptd_q4_adapt_mul_dt (+ quick parity probe).
  - P1.9-F: Fresh disjoint n=12 confirmation (seeds 201..212) + warmed CPU profiling
            (L=64, 256, 768) comparing soft matrix-scan train vs hard O(Ld) 5-tuple eval.

All runs use an equivalent 240-step cosine LR budget (lr=0.015, batch=32, clip=1.0)
with matched tau annealing (0.6 -> 0.12) for discrete/soft-gated models.
TPM primary eval uses mode="hard" (exact 5-tuple semigroup scan) and ALWAYS logs
mode="soft" alongside it to report the exact soft-vs-hard gap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2s
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats as sp_stats
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sakshi.block_ptd.tasks import (
    ANS_0,
    DIST0,
    EOS,
    PAD,
    QUERY,
    ROLE_0,
    SWAP,
    VAL_0,
    VAL_1,
    VOCAB,
    _exact_sign_flip_pvalue,
    _holm_adjust,
    _paired_summary,
    _sample_combined_evidence,
    _sample_long_dwell_discrete,
    _sample_overwrite_conflict,
    _sample_parity,
    _sample_role_binding,
    _sample_unseen_clock_dwell,
    eval_exact_suffix,
)
from sakshi.block_ptd.p15_baselines import (
    MatchedBMRULayer,
    MatchedCMRULayer,
    MatchedGRULayer,
    MatchedNFSMLayer,
    MatchedWrapperLM,
)
from sakshi.block_ptd.p19_baselines import DeltaProductLayer, MinMaxRNCLayer
from sakshi.block_ptd.transport_phase import TransportablePhaseMemoryLayer

RAW_DIR = ROOT / "results" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
RUNS_PATH = RAW_DIR / "block_ptd_p19_runs.json"
CONFIRM_PATH = RAW_DIR / "block_ptd_p19_confirm.json"
PROFILE_PATH = RAW_DIR / "block_ptd_p19_profile.json"
SUMMARY_PATH = RAW_DIR / "block_ptd_p19_summary.json"

TASKS_6 = [
    "role_swap_evidence",
    "long_dwell_discrete",
    "unseen_clock_dwell",
    "combined_evidence",
    "role_binding",
    "overwrite_conflict",
]


# ---------------------------------------------------------------------------
# P1.9-D Discriminating task: role_swap_evidence
# ---------------------------------------------------------------------------

def _sample_role_swap_evidence(
    rng: np.random.Generator,
    batch: int,
    *,
    gap_mult: int = 1,
    swap_mode: str = "half",   # "half" | "always" | "double"
    dt_mode: str = "train",    # "train" ([0.8,1.2]) | "mixed_ood" ([0.4,2.0])
    theta_confirm: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent symbolic dual-role automaton with unfinished evidence across SWAPs.

    State per role r in {0, 1}: (mem[r] in {0,1}, pend_val[r] in {None,0,1}, pend_dur[r] >= 0).
    - ROLE_r sets cur_role = r.
    - VAL_v increments pend_dur[cur_role] if pend_val == v, else resets pend_val=v, pend_dur=dt.
      When pend_dur >= theta_confirm: mem[cur_role] = v and pending clears.
    - Distractors preserve mem AND unfinished pending evidence.
    - SWAP swaps BOTH committed mem[0]<->mem[1] AND unfinished (pend_val, pend_dur)[0]<->[1],
      and clears cur_role so the delayed continuation explicitly addresses a post-swap role.
    - Final [QUERY, ROLE_q] -> exact own-generated [ANS_{mem[q]}, EOS].
    """
    seqs, dts, qps, ys = [], [], [], []
    base_gap = 2
    max_gap = base_gap * gap_mult

    for _ in range(batch):
        mem = [0, 0]
        pend_val: list[int | None] = [None, None]
        pend_dur = [0.0, 0.0]
        cur_role: int | None = None
        toks: list[int] = []
        dt_list: list[float] = []

        def sample_dt(n: int) -> list[float]:
            if dt_mode == "train":
                return rng.uniform(0.8, 1.2, size=n).tolist()
            if dt_mode == "mixed_ood":
                return rng.uniform(0.4, 2.0, size=n).tolist()
            raise ValueError(dt_mode)

        def emit_gap(g: int) -> None:
            if g <= 0:
                return
            toks.extend(rng.integers(DIST0, DIST0 + 4, size=g).tolist())
            dt_list.extend(sample_dt(g))

        def emit_role(r: int) -> None:
            nonlocal cur_role
            toks.append(ROLE_0 + r)
            dt_list.append(1.0)
            cur_role = r

        def emit_val(v: int, d: float) -> None:
            toks.append(VAL_0 + v)
            dt_list.append(float(d))
            if cur_role is not None:
                if pend_val[cur_role] == v:
                    pend_dur[cur_role] += float(d)
                else:
                    pend_val[cur_role] = v
                    pend_dur[cur_role] = float(d)
                if pend_dur[cur_role] >= theta_confirm:
                    mem[cur_role] = v
                    pend_val[cur_role] = None
                    pend_dur[cur_role] = 0.0

        def emit_swap() -> None:
            nonlocal cur_role
            toks.append(SWAP)
            dt_list.append(1.0)
            mem[0], mem[1] = mem[1], mem[0]
            pend_val[0], pend_val[1] = pend_val[1], pend_val[0]
            pend_dur[0], pend_dur[1] = pend_dur[1], pend_dur[0]
            cur_role = None

        def draw_gap() -> int:
            return int(rng.integers(1, max_gap + 1)) if gap_mult == 1 else int(rng.integers(max(1, max_gap // 2), max_gap + 1))

        # 1. Initial corroborated writes to both roles so committed bits are non-trivial.
        order = [0, 1] if int(rng.integers(0, 2)) == 0 else [1, 0]
        for r_init in order:
            emit_gap(draw_gap())
            v_init = int(rng.integers(0, 2))
            emit_role(r_init)
            # Ensure initial burst strictly crosses theta_confirm.
            acc = 0.0
            while acc < theta_confirm + 0.1:
                d = sample_dt(1)[0]
                emit_val(v_init, d)
                acc += d

        # 2. Partial unfinished burst targeting opposite value of role r_p (dur in [2.1, 3.1] < 4.0).
        r_p = int(rng.integers(0, 2))
        v_p = 1 - mem[r_p]
        emit_gap(draw_gap())
        emit_role(r_p)
        p_target = float(rng.uniform(2.1, 3.1))
        acc_p = 0.0
        while acc_p < p_target:
            d = min(float(sample_dt(1)[0]), max(0.4, (theta_confirm - 0.5) - acc_p))
            if acc_p + d >= theta_confirm - 0.25:
                break
            emit_val(v_p, d)
            acc_p += d

        # 3. Optional SWAP(s) transporting BOTH committed mem and unfinished (pend_val, pend_dur)!
        emit_gap(draw_gap())
        if swap_mode == "half":
            n_swaps = int(rng.integers(0, 2))
        elif swap_mode == "always":
            n_swaps = 1
        elif swap_mode == "double":
            n_swaps = 2
        else:
            raise ValueError(swap_mode)
        for sw_i in range(n_swaps):
            emit_swap()
            if sw_i + 1 < n_swaps:
                emit_gap(draw_gap())
        r_post = (1 - r_p) if (n_swaps % 2 == 1) else r_p

        # 4. Contradictory rumor spike (35% chance) OR clean retention gap before continuation.
        emit_gap(draw_gap())
        if float(rng.random()) < 0.35:
            # Rumor either hits r_post (resetting pending!) or hits the other role (must not touch r_post!).
            r_rum = r_post if float(rng.random()) < 0.5 else (1 - r_post)
            emit_role(r_rum)
            v_rum = 1 - v_p if r_rum == r_post else (1 - mem[r_rum])
            emit_val(v_rum, min(sample_dt(1)[0], 1.1))
            emit_gap(draw_gap())

        # 5. Delayed continuation (short burst of ~2.0..2.7 < theta_confirm on its own!):
        #    Flips r_post ONLY if unfinished evidence survived gap + SWAP without rumor reset!
        #    50% targets r_post, 50% targets the other role (which lacks matching pending evidence).
        r_cont = r_post if float(rng.random()) < 0.65 else (1 - r_post)
        emit_role(r_cont)
        c_target = float(rng.uniform(2.0, 2.7))
        acc_c = 0.0
        while acc_c < c_target:
            d = min(float(sample_dt(1)[0]), max(0.4, (theta_confirm - 0.6) - acc_c))
            if acc_c + d >= theta_confirm - 0.35:
                break
            emit_val(v_p, d)
            acc_c += d

        # 6. Final retention gap and query (75% contested role r_post, 25% other role).
        emit_gap(draw_gap())
        q_role = r_post if float(rng.random()) < 0.75 else (1 - r_post)
        toks.append(QUERY)
        dt_list.append(1.0)
        toks.append(ROLE_0 + q_role)
        dt_list.append(1.0)
        q_idx = len(toks) - 1
        ans = ANS_0 + mem[q_role]
        toks.append(ans)
        dt_list.append(1.0)
        seqs.append(toks)
        dts.append(dt_list)
        qps.append(q_idx)
        ys.append([ans, EOS])

    max_len = max(len(s) for s in seqs)
    x = torch.full((batch, max_len), PAD, dtype=torch.long)
    dt = torch.ones((batch, max_len, 1), dtype=torch.float32)
    for i, (s, d) in enumerate(zip(seqs, dts)):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        dt[i, : len(d), 0] = torch.tensor(d, dtype=torch.float32)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


# ---------------------------------------------------------------------------
# Model factory (parameter-matched at d_model=16, VOCAB=16)
# ---------------------------------------------------------------------------

def build_p19_model(name: str, *, d_model: int = 16, conv_width: int = 4) -> tuple[nn.Module, dict, dict, bool]:
    """Return (model, train_kw, eval_kw, uses_tau)."""
    if name == "tpm_full":
        m = TransportablePhaseMemoryLayer(d_model, conv_width=conv_width, n_perms=8, use_commit=True, use_transport=True, use_evidence=True)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True
    if name == "tpm_full_ste":
        m = TransportablePhaseMemoryLayer(d_model, conv_width=conv_width, n_perms=8, use_commit=True, use_transport=True, use_evidence=True, ste_route=True)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True
    if name == "tpm_no_commit":
        m = TransportablePhaseMemoryLayer(d_model, conv_width=conv_width, n_perms=8, use_commit=False, use_transport=True, use_evidence=True)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True
    if name == "tpm_no_transport":
        m = TransportablePhaseMemoryLayer(d_model, conv_width=conv_width, n_perms=8, use_commit=True, use_transport=False, use_evidence=True)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True
    if name == "tpm_no_evidence":
        m = TransportablePhaseMemoryLayer(d_model, conv_width=conv_width, n_perms=8, use_commit=True, use_transport=True, use_evidence=False)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True

    if name == "gru":
        m = MatchedGRULayer(d_model, hidden_dim=10, conv_width=conv_width, dt_input_dim=1)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {}, {}, False
    if name == "bmru_mul_dt":
        m = MatchedBMRULayer(d_model, conv_width=conv_width, dt_input_dim=0)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=0), {}, {}, False
    if name == "cmru_mul_dt":
        m = MatchedCMRULayer(d_model, conv_width=conv_width, dt_input_dim=0)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=0), {}, {}, False
    if name == "nfsm_4":
        m = MatchedNFSMLayer(d_model, num_states=4, block_size=4, conv_width=conv_width, tau=0.35, dt_input_dim=1)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {"mode": "soft"}, {"mode": "hard"}, True
    if name == "minmax_rnc":
        m = MinMaxRNCLayer(d_model, conv_width=conv_width, n_perms=4, dt_input_dim=1)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {}, {}, False
    if name == "deltaproduct":
        m = DeltaProductLayer(d_model, conv_width=conv_width, state_dim=8, n_householder=2, dt_input_dim=1)
        return MatchedWrapperLM(VOCAB, d_model, m, dt_input_dim=1), {}, {}, False
    raise ValueError(f"Unknown P1.9 model: {name}")


def _task_conv_width(task: str) -> int:
    return 1 if task in ("long_dwell_discrete", "unseen_clock_dwell") else 4


def _sample_task(task: str, rng: np.random.Generator, batch: int):
    if task == "role_swap_evidence":
        return _sample_role_swap_evidence(rng, batch, gap_mult=1, swap_mode="half", dt_mode="train")
    if task == "long_dwell_discrete":
        return _sample_long_dwell_discrete(rng, batch, dwell_len=6, total_slots=24)
    if task == "unseen_clock_dwell":
        return _sample_unseen_clock_dwell(rng, batch, n_slots=24, dt_mode="train", theta=5.0)
    if task == "combined_evidence":
        return _sample_combined_evidence(rng, batch, gap_mult=1, d_confirm=6, theta_confirm=4.5, dt_mode="train")
    if task == "role_binding":
        return _sample_role_binding(rng, batch, n_writes=4, max_gap=2)
    if task == "overwrite_conflict":
        return _sample_overwrite_conflict(rng, batch, n_events=4, max_gap=2)
    if task == "parity":
        return _sample_parity(rng, batch, n_bits=8, gap=3)
    raise ValueError(task)


def _get_eval_splits(task: str, seed: int, eval_n: int):
    task_off = _task_offset(task)
    base = seed * 10000 + task_off + 999
    if task == "role_swap_evidence":
        return {
            "in_dist": _sample_role_swap_evidence(np.random.default_rng(base + 1), eval_n, gap_mult=1, swap_mode="half", dt_mode="train"),
            "swap_always": _sample_role_swap_evidence(np.random.default_rng(base + 2), eval_n, gap_mult=1, swap_mode="always", dt_mode="train"),
            "swap_double": _sample_role_swap_evidence(np.random.default_rng(base + 3), eval_n, gap_mult=2, swap_mode="double", dt_mode="train"),
            "len_x4": _sample_role_swap_evidence(np.random.default_rng(base + 4), eval_n, gap_mult=4, swap_mode="half", dt_mode="train"),
            "len_x8": _sample_role_swap_evidence(np.random.default_rng(base + 5), eval_n, gap_mult=8, swap_mode="half", dt_mode="train"),
            "len_x16": _sample_role_swap_evidence(np.random.default_rng(base + 6), eval_n, gap_mult=16, swap_mode="half", dt_mode="train"),
            "clock_ood": _sample_role_swap_evidence(np.random.default_rng(base + 7), eval_n, gap_mult=1, swap_mode="always", dt_mode="mixed_ood"),
        }
    if task == "long_dwell_discrete":
        return {
            "in_dist": _sample_long_dwell_discrete(np.random.default_rng(base + 1), eval_n, 6, 24),
            "dwell_6_long": _sample_long_dwell_discrete(np.random.default_rng(base + 2), eval_n, 6, 72),
            "dwell_12": _sample_long_dwell_discrete(np.random.default_rng(base + 3), eval_n, 12, 72),
            "dwell_24": _sample_long_dwell_discrete(np.random.default_rng(base + 4), eval_n, 24, 96),
            "dwell_48": _sample_long_dwell_discrete(np.random.default_rng(base + 5), eval_n, 48, 120),
        }
    if task == "unseen_clock_dwell":
        return {
            "clock_in": _sample_unseen_clock_dwell(np.random.default_rng(base + 1), eval_n, 24, "train", 5.0),
            "clock_slow_05": _sample_unseen_clock_dwell(np.random.default_rng(base + 2), eval_n, 36, "slow_05", 5.0),
            "clock_fast_18": _sample_unseen_clock_dwell(np.random.default_rng(base + 3), eval_n, 24, "fast_18", 5.0),
            "clock_mixed_ood": _sample_unseen_clock_dwell(np.random.default_rng(base + 4), eval_n, 32, "mixed_ood", 5.0),
        }
    if task == "combined_evidence":
        return {
            "x1": _sample_combined_evidence(np.random.default_rng(base + 1), eval_n, gap_mult=1, d_confirm=6, theta_confirm=4.5),
            "x2": _sample_combined_evidence(np.random.default_rng(base + 2), eval_n, gap_mult=2, d_confirm=6, theta_confirm=4.5),
            "x4": _sample_combined_evidence(np.random.default_rng(base + 3), eval_n, gap_mult=4, d_confirm=6, theta_confirm=4.5),
            "x8": _sample_combined_evidence(np.random.default_rng(base + 4), eval_n, gap_mult=8, d_confirm=6, theta_confirm=4.5),
            "x16": _sample_combined_evidence(np.random.default_rng(base + 5), eval_n, gap_mult=16, d_confirm=6, theta_confirm=4.5),
            "x32": _sample_combined_evidence(np.random.default_rng(base + 6), eval_n, gap_mult=32, d_confirm=6, theta_confirm=4.5),
        }
    if task == "role_binding":
        return {
            "in_dist": _sample_role_binding(np.random.default_rng(base + 1), eval_n, 4, 2),
            "len_x8": _sample_role_binding(np.random.default_rng(base + 2), eval_n, 4, 16),
            "dist_ood": _sample_role_binding(np.random.default_rng(base + 3), eval_n, 8, 6),
        }
    if task == "overwrite_conflict":
        return {
            "in_dist": _sample_overwrite_conflict(np.random.default_rng(base + 1), eval_n, 4, 2),
            "len_x8": _sample_overwrite_conflict(np.random.default_rng(base + 2), eval_n, 4, 16),
            "dist_ood": _sample_overwrite_conflict(np.random.default_rng(base + 3), eval_n, 8, 6),
        }
    if task == "parity":
        return {
            "in_dist": _sample_parity(np.random.default_rng(base + 1), eval_n, n_bits=8, gap=3),
            "len_x2": _sample_parity(np.random.default_rng(base + 2), eval_n, n_bits=16, gap=3),
        }
    raise ValueError(task)


def _eval_splits(model: nn.Module, splits: dict, kw: dict) -> tuple[dict[str, float], float, float]:
    out: dict[str, float] = {}
    id_acc = 0.0
    ood_vals: list[float] = []
    for k, (x, dt, qp, y) in splits.items():
        acc = eval_exact_suffix(model, x, dt, qp, y, kw)
        out[k] = round(acc, 5)
        if k in ("in_dist", "clock_in", "x1"):
            id_acc = acc
        else:
            ood_vals.append(acc)
    ood_mean = float(np.mean(ood_vals)) if ood_vals else id_acc
    return out, id_acc, ood_mean


def _task_offset(task: str) -> int:
    return int.from_bytes(blake2s(task.encode(), digest_size=4).digest(), "little")


def _worker(job: dict) -> dict:
    torch.set_num_threads(1)
    model_name = job["model"]
    task = job["task"]
    seed = job["seed"]
    steps = job.get("steps", 240)
    batch_size = job.get("batch_size", 32)
    eval_n = job.get("eval_n", 96)
    lr = job.get("lr", 0.015)
    cw = _task_conv_width(task)

    torch.manual_seed(seed)
    task_off = _task_offset(task)
    tr_rng = np.random.default_rng(seed * 1000 + task_off)
    model, train_kw, eval_kw, uses_tau = build_p19_model(model_name, d_model=16, conv_width=cw)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.perf_counter()
    final_loss = 0.0
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        kw = dict(train_kw)
        if uses_tau:
            tau_val = 0.60 - 0.48 * frac  # 0.60 -> 0.12
            kw["tau"] = tau_val
            if model_name.startswith("tpm_"):
                kw["tau_p"] = 0.80 - 0.55 * frac  # gentler router anneal: 0.80 -> 0.25

        x, dt, qp, y = _sample_task(task, tr_rng, batch_size)
        vm = x != PAD
        opt.zero_grad()
        logits = model(x, dt_scale=dt, valid_mask=vm, **kw)
        b_idx = torch.arange(x.shape[0])
        loss_ans = torch.nn.functional.cross_entropy(logits[b_idx, qp], y[:, 0])
        loss_eos = torch.nn.functional.cross_entropy(logits[b_idx, qp + 1], y[:, 1])
        loss = loss_ans + loss_eos
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())

    train_s = time.perf_counter() - t0
    splits = _get_eval_splits(task, seed, eval_n)
    ev_out, id_acc, ood_mean = _eval_splits(model, splits, eval_kw)

    # For models with soft train vs hard eval, also record soft eval to quantify soft-hard gap!
    soft_ood = None
    diag: dict[str, float] = {}
    if model_name.startswith("tpm_") or model_name in ("nfsm_4", "ptd_q4_adapt_mul_dt"):
        soft_kw = dict(train_kw)
        soft_kw["tau"] = 0.12
        if model_name.startswith("tpm_"):
            soft_kw["tau_p"] = 0.25
        _, _, soft_ood = _eval_splits(model, splits, soft_kw)
        if model_name.startswith("tpm_"):
            with torch.no_grad():
                sx, sdt, _, _ = splits["swap_always"] if "swap_always" in splits else next(iter(splits.values()))
                svm = sx != PAD
                h_emb = model.embedding(sx)
                _, diag = model.mixer(h_emb, dt_scale=sdt, valid_mask=svm, mode="hard", return_diagnostics=True)
                # Mechanistic routing check: non-identity perm rate specifically on SWAP tokens vs non-SWAP tokens!
                if getattr(model.mixer, "proj_perm", None) is not None and (sx == SWAP).any():
                    _, _, _, _, _, _, _, pid = model.mixer._controls(h_emb, sdt, svm, 0.25)
                    sw_mask = sx == SWAP
                    ns_mask = svm & (~sw_mask)
                    diag["swap_non_id_frac"] = round(float((pid[sw_mask] != 0).float().mean().item()), 4)
                    diag["nonswap_non_id_frac"] = round(float((pid[ns_mask] != 0).float().mean().item()), 4)

    return {
        "model": model_name,
        "task": task,
        "seed": seed,
        "cw": cw,
        "params": n_params,
        "train_s": round(train_s, 2),
        "final_loss": round(final_loss, 4),
        "id_acc": round(id_acc, 5),
        "ood_mean": round(ood_mean, 5),
        "soft_ood_mean": round(soft_ood, 5) if soft_ood is not None else None,
        "soft_hard_gap": round(soft_ood - ood_mean, 5) if soft_ood is not None else None,
        "splits": ev_out,
        "diag": diag,
    }


def _load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _run_jobs(jobs: list[dict], out_path: Path, workers: int, label: str) -> list[dict]:
    existing = _load_json(out_path)
    done_keys = {(r["model"], r["task"], r["seed"]) for r in existing}
    todo = [j for j in jobs if (j["model"], j["task"], j["seed"]) not in done_keys]
    print(f"[{label}] total={len(jobs)} cached={len(jobs)-len(todo)} todo={len(todo)} workers={workers}", flush=True)
    if not todo:
        return existing

    t0 = time.perf_counter()
    results = list(existing)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_worker, todo), 1):
            results.append(res)
            if i % 10 == 0 or i == len(todo):
                _save_json(out_path, results)
                elapsed = time.perf_counter() - t0
                rate = elapsed / i
                eta = rate * (len(todo) - i)
                print(
                    f"  [{label}] {i}/{len(todo)} ({res['model']} {res['task']} s={res['seed']} "
                    f"ood={res['ood_mean']:.3f} soft={res['soft_ood_mean']} t={res['train_s']:.1f}s) "
                    f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
    _save_json(out_path, results)
    return results


def _run_probe() -> None:
    print("=== P1.9 Probe: params, carried state, task balance, 1-seed timing ===", flush=True)
    rng = np.random.default_rng(123)
    for sm in ("half", "always", "double"):
        for gm in (1, 4, 8, 16):
            if sm != "half" and gm != 1:
                continue
            x, dt, qp, y = _sample_role_swap_evidence(rng, 256, gap_mult=gm, swap_mode=sm)
            pos_rate = float((y[:, 0] == ANS_0 + 1).float().mean().item())
            lens = (x != PAD).sum(dim=1).float()
            print(f"  role_swap_evidence(swap={sm:6s}, gap=x{gm:2d}): len mean={lens.mean():.1f} max={int(lens.max())} pos_rate={pos_rate:.3f}")
    # Check baseline param counts at cw=4 and cw=1.
    for mname in [
        "tpm_full", "tpm_no_commit", "tpm_no_transport", "tpm_no_evidence",
        "gru", "bmru_mul_dt", "cmru_mul_dt", "nfsm_4", "minmax_rnc", "deltaproduct",
    ]:
        lm4, _, _, _ = build_p19_model(mname, d_model=16, conv_width=4)
        lm1, _, _, _ = build_p19_model(mname, d_model=16, conv_width=1)
        p4 = sum(p.numel() for p in lm4.parameters())
        p1 = sum(p.numel() for p in lm1.parameters())
        st = lm4.mixer.carried_state_floats(768) if hasattr(lm4.mixer, "carried_state_floats") else -1
        print(f"  {mname:20s}: params(cw4)={p4:5d}  params(cw1)={p1:5d}  state(L=768)={st:4d}")
    # Time 1 run (240 steps) of key models on role_swap_evidence.
    print("  Timing 1 full 240-step run on role_swap_evidence:", flush=True)
    for mname in ["tpm_full", "bmru_mul_dt", "minmax_rnc", "deltaproduct", "gru"]:
        r = _worker({"model": mname, "task": "role_swap_evidence", "seed": 999, "steps": 240})
        print(f"    {mname:15s}: train_s={r['train_s']:5.2f}s  id={r['id_acc']:.3f}  ood={r['ood_mean']:.3f}  soft={r['soft_ood_mean']}  diag={r['diag']}", flush=True)


def _run_profile() -> None:
    print("=== P1.9-F Warmed CPU Profiling (B=4, d=16, cw=4) ===", flush=True)
    torch.set_num_threads(1)
    configs = [
        ("tpm_diag_hard", "tpm_no_transport", {"mode": "hard"}),
        ("tpm_diag_soft", "tpm_no_transport", {"mode": "soft"}),
        ("tpm_full_hard", "tpm_full", {"mode": "hard"}),
        ("tpm_full_soft", "tpm_full", {"mode": "soft"}),
        ("bmru_mul_dt", "bmru_mul_dt", {}),
        ("cmru_mul_dt", "cmru_mul_dt", {}),
        ("nfsm_4_hard", "nfsm_4", {"mode": "hard"}),
        ("minmax_rnc", "minmax_rnc", {}),
        ("deltaproduct", "deltaproduct", {}),
        ("gru", "gru", {}),
    ]
    rows = []
    for label, mname, kw in configs:
        model, tr_kw, _, _ = build_p19_model(mname, d_model=16, conv_width=4)
        n_params = sum(p.numel() for p in model.parameters())
        st768 = model.mixer.carried_state_floats(768) if hasattr(model.mixer, "carried_state_floats") else -1
        entry = {"label": label, "model": mname, "params": n_params, "state_L768": st768, "prefill_ms": {}, "train_step_ms": {}}
        for length in (64, 256, 768):
            x = torch.randint(2, 12, (4, length))
            dt = torch.ones(4, length, 1)
            vm = torch.ones(4, length, dtype=torch.bool)
            # Warmup + timed prefill.
            with torch.no_grad():
                for _ in range(3):
                    _ = model(x, dt_scale=dt, valid_mask=vm, **kw)
                times = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    _ = model(x, dt_scale=dt, valid_mask=vm, **kw)
                    times.append((time.perf_counter() - t0) * 1000.0)
            entry["prefill_ms"][str(length)] = round(float(np.median(times)), 2)

            # Train step timing (only for trainable forward mode!).
            if label not in ("tpm_diag_hard", "tpm_full_hard", "nfsm_4_hard"):
                opt = torch.optim.AdamW(model.parameters(), lr=0.01)
                for _ in range(2):
                    opt.zero_grad()
                    model(x, dt_scale=dt, valid_mask=vm, **tr_kw).pow(2).mean().backward()
                    opt.step()
                t_tr = []
                for _ in range(8):
                    t0 = time.perf_counter()
                    opt.zero_grad()
                    model(x, dt_scale=dt, valid_mask=vm, **tr_kw).pow(2).mean().backward()
                    opt.step()
                    t_tr.append((time.perf_counter() - t0) * 1000.0)
                entry["train_step_ms"][str(length)] = round(float(np.median(t_tr)), 2)
        rows.append(entry)
        print(f"  {label:15s}: params={n_params:5d} state768={st768:4d} prefill={entry['prefill_ms']} train={entry['train_step_ms']}", flush=True)
    _save_json(PROFILE_PATH, rows)


def _compute_stats() -> None:
    runs = _load_json(RUNS_PATH)
    conf = _load_json(CONFIRM_PATH)
    prof = _load_json(PROFILE_PATH)

    def summarize_group(rows: list[dict], tasks: list[str]) -> dict:
        by_model: dict[str, dict[str, dict[int, float]]] = {}
        by_model_soft: dict[str, list[float]] = {}
        by_model_splits: dict[str, dict[str, dict[str, list[float]]]] = {}
        by_model_diag: dict[str, dict[str, dict[str, list[float]]]] = {}
        for r in rows:
            if r["task"] not in tasks:
                continue
            by_model.setdefault(r["model"], {}).setdefault(r["task"], {})[r["seed"]] = r["ood_mean"]
            if r["soft_hard_gap"] is not None:
                by_model_soft.setdefault(r["model"], []).append(r["soft_hard_gap"])
            for sk, sv in r["splits"].items():
                by_model_splits.setdefault(r["model"], {}).setdefault(r["task"], {}).setdefault(sk, []).append(sv)
            for dk, dv in r.get("diag", {}).items():
                by_model_diag.setdefault(r["model"], {}).setdefault(r["task"], {}).setdefault(dk, []).append(dv)

        table = {}
        macro_seeds: dict[str, dict[int, float]] = {}
        for m, tmap in by_model.items():
            t_means = {}
            t_collapse = {}
            t_win90 = {}
            common_seeds = None
            for t in tasks:
                if t in tmap:
                    vals = list(tmap[t].values())
                    t_means[t] = round(float(np.mean(vals)), 5)
                    t_collapse[t] = f"{sum(v < 0.60 for v in vals)}/{len(vals)}"
                    t_win90[t] = f"{sum(v >= 0.90 for v in vals)}/{len(vals)}"
                    s_set = set(tmap[t].keys())
                    common_seeds = s_set if common_seeds is None else (common_seeds & s_set)
            macro_vals = {}
            if common_seeds and len(tmap) == len(tasks):
                for s in sorted(common_seeds):
                    macro_vals[s] = float(np.mean([tmap[t][s] for t in tasks]))
                macro_seeds[m] = macro_vals
            mv = list(macro_vals.values())
            table[m] = {
                "n_seeds": len(mv),
                "macro_ood_mean": round(float(np.mean(mv)), 5) if mv else None,
                "macro_ood_sd": round(float(np.std(mv, ddof=1)), 5) if len(mv) > 1 else 0.0,
                "task_means": t_means,
                "task_collapse_lt60": t_collapse,
                "task_ge90": t_win90,
                "soft_hard_gap_mean": round(float(np.mean(by_model_soft[m])), 5) if m in by_model_soft else None,
                "split_means": {
                    t: {sk: round(float(np.mean(svs)), 5) for sk, svs in smap.items()}
                    for t, smap in by_model_splits.get(m, {}).items()
                },
                "diag_means": {
                    t: {dk: round(float(np.mean(dvs)), 4) for dk, dvs in dmap.items()}
                    for t, dmap in by_model_diag.get(m, {}).items()
                },
            }

        # Paired tests anchored on a given reference model.
        def paired_for(ref: str) -> list[dict]:
            out_p = []
            if ref not in macro_seeds:
                return out_p
            others = [o for o in sorted(macro_seeds.keys()) if o != ref]
            m_fam = max(1, sum(len(set(macro_seeds[ref]) & set(macro_seeds[o])) >= 3 for o in others))
            p_t_map: dict[str, float] = {}
            p_sf_map: dict[str, float] = {}
            for other in others:
                cs = sorted(set(macro_seeds[ref]) & set(macro_seeds[other]))
                if len(cs) < 3:
                    continue
                va = [macro_seeds[ref][s] for s in cs]
                vb = [macro_seeds[other][s] for s in cs]
                ps = _paired_summary(va, vb, target_pp=0.03, m_family=m_fam)
                ps["comparison"] = f"{ref} - {other}"
                out_p.append(ps)
                p_t_map[ps["comparison"]] = ps["p_t_unadj"]
                p_sf_map[ps["comparison"]] = ps["p_sign_flip"]
            if p_t_map:
                pt_h = _holm_adjust(p_t_map)
                ps_h = _holm_adjust(p_sf_map)
                for row in out_p:
                    k = row["comparison"]
                    row["p_t_holm"] = round(pt_h[k], 5)
                    row["p_sf_holm"] = round(ps_h[k], 5)
            return out_p

        return {"table": table, "paired_vs_tpm_full": paired_for("tpm_full"), "paired_vs_tpm_no_transport": paired_for("tpm_no_transport")}

    tasks5 = [t for t in TASKS_6 if t != "role_swap_evidence"]
    pilot_summary = summarize_group(runs, TASKS_6)
    pilot_5_summary = summarize_group(runs, tasks5)
    parity_summary = summarize_group(runs, ["parity"])
    confirm_summary = summarize_group(conf, TASKS_6) if conf else {}
    confirm_5_summary = summarize_group(conf, tasks5) if conf else {}
    summary = {
        "pilot_6task": pilot_summary,
        "pilot_5task": pilot_5_summary,
        "parity": parity_summary,
        "confirm_6task": confirm_summary,
        "confirm_5task": confirm_5_summary,
        "profile": prof,
    }
    _save_json(SUMMARY_PATH, summary)

    for title, grp, ref in [
        ("P1.9 PILOT 5-TASK MACRO-OOD (n=5, seeds 42..46)", pilot_5_summary, "paired_vs_tpm_no_transport"),
        ("P1.9 PILOT 6-TASK MACRO-OOD (n=5, seeds 42..46)", pilot_summary, "paired_vs_tpm_no_transport"),
        ("P1.9-F FRESH CONFIRM 5-TASK (n=12, seeds 201..212)", confirm_5_summary, "paired_vs_tpm_no_transport"),
        ("P1.9-F FRESH CONFIRM 6-TASK (n=12, seeds 201..212)", confirm_summary, "paired_vs_tpm_no_transport"),
    ]:
        if not grp.get("table"):
            continue
        print(f"\n=== {title} ===", flush=True)
        for m, d in sorted(grp["table"].items(), key=lambda kv: -(kv[1]["macro_ood_mean"] or 0)):
            if d["macro_ood_mean"] is not None:
                print(f"  {m:20s}: macro={d['macro_ood_mean']*100:5.2f}%±{d['macro_ood_sd']*100:4.2f}%  gap={d['soft_hard_gap_mean']}  tasks={ {k: round(v*100,1) for k,v in d['task_means'].items()} }")
        print(f"--- Paired ({ref}) ---")
        for p in sorted(grp.get(ref, []), key=lambda x: -x["mean_diff_pp"]):
            print(f"  {p['comparison']:36s}: diff={p['mean_diff_pp']:+6.2f}pp  CI=[{p['ci95_lo_pp']:+6.2f},{p['ci95_hi_pp']:+6.2f}]  p_t_holm={p.get('p_t_holm')}  p_sf_holm={p.get('p_sf_holm')}  n*={p['n_needed_80pct_power_3pp']}")


def main() -> None:
    global RUNS_PATH, CONFIRM_PATH, PROFILE_PATH, SUMMARY_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all", choices=["probe", "ablate", "bench", "parity", "swap_diag", "confirm", "profile", "stats", "all"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "p19_reruns")
    args = ap.parse_args()
    out = args.output_dir.resolve()
    if args.workers < 1 or out.is_relative_to(RAW_DIR.resolve()):
        ap.error("Use positive workers and an output directory outside the immutable P1.9 archive")
    SUMMARY_PATH = args.output_dir / SUMMARY_PATH.name
    if args.section != "stats":
        RUNS_PATH = args.output_dir / RUNS_PATH.name
        CONFIRM_PATH = args.output_dir / CONFIRM_PATH.name
        PROFILE_PATH = args.output_dir / PROFILE_PATH.name

    pilot_seeds = [42, 43, 44, 45, 46]
    confirm_seeds = list(range(201, 213))  # 12 disjoint fresh seeds!

    if args.section == "probe":
        _run_probe()
        return

    if args.section in ("ablate", "all"):
        jobs = [
            {"model": m, "task": t, "seed": s, "steps": 240}
            for m in ["tpm_full", "tpm_no_commit", "tpm_no_transport", "tpm_no_evidence"]
            for t in TASKS_6
            for s in pilot_seeds
        ]
        _run_jobs(jobs, RUNS_PATH, args.workers, "ablate")

    if args.section in ("bench", "all"):
        jobs = [
            {"model": m, "task": t, "seed": s, "steps": 240}
            for m in ["gru", "bmru_mul_dt", "cmru_mul_dt", "nfsm_4", "minmax_rnc", "deltaproduct"]
            for t in TASKS_6
            for s in pilot_seeds
        ]
        _run_jobs(jobs, RUNS_PATH, args.workers, "bench")

    if args.section in ("parity", "all"):
        jobs = [
            {"model": m, "task": "parity", "seed": s, "steps": 240}
            for m in ["tpm_full", "tpm_no_transport", "nfsm_4", "minmax_rnc", "gru"]
            for s in [42, 43, 44]
        ]
        _run_jobs(jobs, RUNS_PATH, args.workers, "parity")

    if args.section == "swap_diag":
        jobs = [
            {"model": m, "task": "role_swap_evidence", "seed": s, "steps": 480}
            for m in ["tpm_full_ste", "tpm_full", "tpm_no_transport", "deltaproduct", "gru"]
            for s in [42, 43, 44]
        ]
        _run_jobs(jobs, args.output_dir / "block_ptd_p19_swap_diag.json", args.workers, "swap_diag")
        return

    if args.section in ("confirm", "all"):
        jobs = [
            {"model": m, "task": t, "seed": s, "steps": 240}
            for m in ["tpm_no_transport", "gru", "deltaproduct", "minmax_rnc", "bmru_mul_dt"]
            for t in TASKS_6
            for s in confirm_seeds
        ]
        _run_jobs(jobs, CONFIRM_PATH, args.workers, "confirm")

    if args.section in ("profile", "all"):
        _run_profile()

    if args.section in ("stats", "all"):
        _compute_stats()


if __name__ == "__main__":
    main()
