"""Self-contained synthetic benchmarks, exact suffix eval, and paired stats for Dual-State PTD."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sp_stats
import torch

# Shared token vocabulary (raw IDs, ordinary learned embedding).
PAD = 0
EOS = 1
DIST0 = 2       # distractors 2..5
VAL_0 = 6       # value 0 (negative / write 0)
VAL_1 = 7       # value 1 (positive / write 1)
RETRACT = 8
QUERY = 9
ANS_0 = 10      # answer tokens 10..11
ROLE_0 = 12     # roles 12..13
SWAP = 14
VOCAB = 16


def _sample_long_dwell_discrete(
    rng: np.random.Generator,
    batch: int,
    dwell_len: int,
    total_slots: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Contiguous burst of `dwell_len` VAL_1 tokens vs scattered exact same count (max run <= 2)."""
    seqs, dts, qps, ys = [], [], [], []
    if dwell_len < 3:
        raise ValueError("Compared to negatives with runs of up to two, dwell_len must be >= 3")
    min_neg_slots = 2 * dwell_len - 1
    n_slots = max(total_slots, min_neg_slots)
    for _ in range(batch):
        label = int(rng.integers(0, 2))
        toks = rng.integers(DIST0, DIST0 + 4, size=n_slots).tolist()
        if label == 1:
            start = int(rng.integers(0, n_slots - dwell_len + 1))
            for k in range(dwell_len):
                toks[start + k] = VAL_1
        else:
            rem = dwell_len
            chunks: list[int] = []
            while rem > 0:
                if rem == 1:
                    chunks.append(1)
                    rem -= 1
                else:
                    c = int(rng.choice([1, 2], p=[0.4, 0.6]))
                    chunks.append(c)
                    rem -= c
            n_gaps = len(chunks) + 1
            extra_gaps = n_slots - dwell_len - (len(chunks) - 1)
            cuts = sorted(rng.integers(0, extra_gaps + 1, size=n_gaps - 1).tolist())
            bins = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [extra_gaps - cuts[-1]]
            pos = 0
            for idx, c in enumerate(chunks):
                pos += bins[idx] + (1 if idx > 0 else 0)
                for _k in range(c):
                    toks[pos] = VAL_1
                    pos += 1
        q_idx = len(toks)
        toks.append(QUERY)
        ans = ANS_0 + label
        toks.append(ans)
        seqs.append(toks)
        dts.append([1.0] * len(toks))
        qps.append(q_idx)
        ys.append([ans, EOS])
    x = torch.tensor(seqs, dtype=torch.long)
    dt = torch.tensor(dts, dtype=torch.float32).unsqueeze(-1)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _sample_unseen_clock_dwell(
    rng: np.random.Generator,
    batch: int,
    n_slots: int,
    dt_mode: str,
    theta: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Elapsed-duration dwell task with irregular public clock deltas `dt_t`."""
    seqs, dts, qps, ys = [], [], [], []
    for _ in range(batch):
        if dt_mode == "train":
            dt_vals = rng.uniform(0.8, 1.2, size=n_slots)
        elif dt_mode == "slow_05":
            dt_vals = np.full(n_slots, 0.5, dtype=np.float64)
        elif dt_mode == "fast_18":
            dt_vals = np.full(n_slots, 1.8, dtype=np.float64)
        elif dt_mode == "mixed_ood":
            dt_vals = rng.uniform(0.4, 2.0, size=n_slots)
        else:
            raise ValueError(dt_mode)

        label = int(rng.integers(0, 2))
        toks = rng.integers(DIST0, DIST0 + 4, size=n_slots).tolist()
        if label == 1:
            target = theta + float(rng.uniform(0.3, 2.2))
            placed = False
            for _try in range(40):
                start = int(rng.integers(0, max(1, n_slots - 3)))
                acc = 0.0
                end = start
                while end < n_slots and acc < target:
                    acc += float(dt_vals[end])
                    end += 1
                if acc >= theta + 0.15:
                    for k in range(start, end):
                        toks[k] = VAL_1
                    placed = True
                    break
            if not placed:
                toks[:] = [VAL_1] * n_slots
        else:
            max_run_dur = theta - 0.6
            total_pos = 0.0
            target_total = theta + 1.5
            order = list(range(n_slots))
            rng.shuffle(order)
            is_pos = [False] * n_slots
            for pos in order:
                if total_pos >= target_total:
                    break
                is_pos[pos] = True
                l = pos
                while l > 0 and is_pos[l - 1]:
                    l -= 1
                r = pos
                while r + 1 < n_slots and is_pos[r + 1]:
                    r += 1
                if float(dt_vals[l : r + 1].sum()) > max_run_dur:
                    is_pos[pos] = False
                else:
                    total_pos += float(dt_vals[pos])
            for i in range(n_slots):
                if is_pos[i]:
                    toks[i] = VAL_1

        best_run = 0.0
        cur = 0.0
        for i in range(n_slots):
            if toks[i] == VAL_1:
                cur += float(dt_vals[i])
                if cur > best_run:
                    best_run = cur
            else:
                cur = 0.0
        true_lbl = 1 if best_run >= theta else 0
        q_idx = len(toks)
        toks.append(QUERY)
        ans = ANS_0 + true_lbl
        toks.append(ans)
        seqs.append(toks)
        dts.append(dt_vals.tolist() + [1.0, 1.0])
        qps.append(q_idx)
        ys.append([ans, EOS])
    x = torch.tensor(seqs, dtype=torch.long)
    dt = torch.tensor(dts, dtype=torch.float32).unsqueeze(-1)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _sample_combined_evidence(
    rng: np.random.Generator,
    batch: int,
    *,
    gap_mult: int = 1,
    d_confirm: int = 6,
    theta_confirm: float = 4.5,
    dt_mode: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overwrite + 2-role binding + contradictory rumor spikes + sustained timed accumulation."""
    seqs, dts, qps, ys = [], [], [], []
    base_gap = 2
    max_gap = base_gap * gap_mult
    for _ in range(batch):
        mem = [0, 0]
        toks: list[int] = []
        dt_list: list[float] = []

        def add_gap(g_len: int) -> None:
            if g_len <= 0:
                return
            toks.extend(rng.integers(DIST0, DIST0 + 4, size=g_len).tolist())
            if dt_mode == "train":
                dt_list.extend(rng.uniform(0.85, 1.15, size=g_len).tolist())
            else:
                dt_list.extend([1.0] * g_len)

        r_order = [0, 1] if int(rng.integers(0, 2)) == 0 else [1, 0]
        plan = [
            (r_order[0], "confirm", int(rng.integers(0, 2))),
            (r_order[1], "confirm", int(rng.integers(0, 2))),
        ]
        for _ev in range(2):
            role = int(rng.integers(0, 2))
            kind = str(rng.choice(["confirm", "rumor"], p=[0.48, 0.52]))
            val = int(rng.integers(0, 2)) if kind == "confirm" else 0
            plan.append((role, kind, val))

        for role, kind, val in plan:
            g = int(rng.integers(1, max_gap + 1)) if gap_mult == 1 else int(rng.integers(max(1, max_gap // 2), max_gap + 1))
            add_gap(g)
            val_tok = VAL_0 + (val if kind == "confirm" else 1 - mem[role])
            toks.append(ROLE_0 + role)
            dt_list.append(1.0)
            if kind == "confirm":
                if dt_mode == "train":
                    n_rep = d_confirm
                    b_dt = rng.uniform(0.85, 1.15, size=n_rep).tolist()
                    while sum(b_dt) < theta_confirm + 0.1:
                        n_rep += 1
                        b_dt.append(float(rng.uniform(0.85, 1.15)))
                else:
                    n_rep = d_confirm
                    b_dt = [1.0] * n_rep
                toks.extend([val_tok] * n_rep)
                dt_list.extend(b_dt)
                mem[role] = val
            else:
                n_rum = int(rng.choice([1, 2]))
                toks.extend([val_tok] * n_rum)
                dt_list.extend(rng.uniform(0.7, 1.0, size=n_rum).tolist() if dt_mode == "train" else [0.9] * n_rum)

        end_gap = int(rng.integers(1, max_gap + 2)) if gap_mult == 1 else int(rng.integers(max(1, max_gap // 2), max_gap + 1))
        add_gap(end_gap)
        q_role = int(rng.integers(0, 2))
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


def _sample_role_binding(rng: np.random.Generator, batch: int, n_writes: int, max_gap: int):
    seqs, qps, ys = [], [], []
    for _ in range(batch):
        mem = [0, 0]
        toks = []
        for _w in range(n_writes):
            toks.extend(rng.integers(DIST0, DIST0 + 4, size=int(rng.integers(0, max_gap + 1))).tolist())
            r = int(rng.integers(0, 2))
            v = int(rng.integers(0, 2))
            toks.append(ROLE_0 + r)
            toks.append(VAL_0 + v)
            mem[r] = v
        toks.extend(rng.integers(DIST0, DIST0 + 4, size=int(rng.integers(1, max_gap + 2))).tolist())
        qr = int(rng.integers(0, 2))
        toks.append(QUERY)
        toks.append(ROLE_0 + qr)
        q_idx = len(toks) - 1
        ans = ANS_0 + mem[qr]
        toks.append(ans)
        seqs.append(toks)
        qps.append(q_idx)
        ys.append([ans, EOS])
    max_len = max(len(s) for s in seqs)
    x = torch.full((batch, max_len), PAD, dtype=torch.long)
    dt = torch.ones((batch, max_len, 1), dtype=torch.float32)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _sample_overwrite_conflict(rng: np.random.Generator, batch: int, n_events: int, max_gap: int):
    seqs, qps, ys = [], [], []
    for _ in range(batch):
        st = 0
        toks = []
        for _e in range(n_events):
            toks.extend(rng.integers(DIST0, DIST0 + 4, size=int(rng.integers(0, max_gap + 1))).tolist())
            op = int(rng.choice([VAL_1, VAL_0, RETRACT], p=[0.42, 0.42, 0.16]))
            toks.append(op)
            st = 1 if op == VAL_1 else 0
        toks.extend(rng.integers(DIST0, DIST0 + 4, size=int(rng.integers(1, max_gap + 2))).tolist())
        q_idx = len(toks)
        toks.append(QUERY)
        ans = ANS_0 + st
        toks.append(ans)
        seqs.append(toks)
        qps.append(q_idx)
        ys.append([ans, EOS])
    max_len = max(len(s) for s in seqs)
    x = torch.full((batch, max_len), PAD, dtype=torch.long)
    dt = torch.ones((batch, max_len, 1), dtype=torch.float32)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _sample_parity(rng: np.random.Generator, batch: int, n_bits: int, gap: int = 3):
    seqs, qps, ys = [], [], []
    for _ in range(batch):
        par = 0
        toks = []
        for _b in range(n_bits):
            bit = int(rng.integers(0, 2))
            toks.append(VAL_1 if bit == 1 else VAL_0)
            par ^= bit
            toks.extend(rng.integers(DIST0, DIST0 + 4, size=gap).tolist())
        q_idx = len(toks)
        toks.append(QUERY)
        ans = ANS_0 + par
        toks.append(ans)
        seqs.append(toks)
        qps.append(q_idx)
        ys.append([ans, EOS])
    max_len = max(len(s) for s in seqs)
    x = torch.full((batch, max_len), PAD, dtype=torch.long)
    dt = torch.ones((batch, max_len, 1), dtype=torch.float32)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, dt, torch.tensor(qps, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def eval_exact_suffix(
    model: torch.nn.Module,
    x: torch.Tensor,
    dt: torch.Tensor,
    qp: torch.Tensor,
    y: torch.Tensor,
    eval_kw: dict,
    *,
    chunk: int = 48,
) -> float:
    """Exact own-generated 2-token suffix accuracy [answer, EOS]."""
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = len(x)
    if total == 0 or chunk < 1:
        raise ValueError("Evaluation needs examples and a positive chunk size")
    with torch.no_grad():
        for start in range(0, total, chunk):
            xb = x[start : start + chunk].to(device)
            dtb = dt[start : start + chunk].to(device)
            qpb = qp[start : start + chunk].to(device)
            yb = y[start : start + chunk].to(device)
            rows = torch.arange(len(xb), device=device)
            x_own = xb.clone()
            x_own[rows, qpb + 1] = PAD
            logits = model(x_own, dt_scale=dtb, valid_mask=(x_own != PAD), **eval_kw)
            pred_ans = logits[rows, qpb].argmax(dim=-1)
            x_own[rows, qpb + 1] = pred_ans
            own_valid = xb != PAD
            own_valid[rows, qpb + 1] = True
            logits2 = model(x_own, dt_scale=dtb, valid_mask=own_valid, **eval_kw)
            pred_eos = logits2[rows, qpb + 1].argmax(dim=-1)
            correct += int(((pred_ans == yb[:, 0]) & (pred_eos == yb[:, 1])).sum().item())
    return correct / float(total)


def _exact_sign_flip_pvalue(diffs: np.ndarray) -> float:
    """Two-sided sign-flip p-value, exact through 16 pairs and seeded thereafter."""
    n = len(diffs)
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0
    exact = n <= 16
    total = 1 << n if exact else 65_536
    rng = np.random.default_rng(42)
    extreme = 0
    for start in range(0, total, 1024):
        count = min(1024, total - start)
        if exact:
            indices = np.arange(start, start + count)[:, None]
            bits = (indices >> np.arange(n)) & 1
        else:
            bits = rng.integers(0, 2, size=(count, n))
        flipped = ((2 * bits - 1) * diffs).mean(axis=1)
        extreme += int(np.count_nonzero(np.abs(flipped) >= obs - 1e-12))
    return extreme / total if exact else (extreme + 1) / (total + 1)


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running = max(running, val)
        adj[name] = running
    return adj


def _paired_summary(ptd_vals: list[float], base_vals: list[float], target_pp: float = 0.03, m_family: int = 7) -> dict:
    a = np.asarray(ptd_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Paired summaries require nonempty, finite vectors of the same shape")
    d = a - b
    n = len(d)
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if sd_d > 0.0:
        t_stat = mean_d / se
        p_t = float(2.0 * sp_stats.t.sf(abs(t_stat), df=n - 1))
        alpha_bonf = 0.05 / max(1, m_family)
        z_a = float(sp_stats.norm.ppf(1.0 - alpha_bonf / 2.0))
        z_b = float(sp_stats.norm.ppf(0.80))
        n_power = math.ceil(((z_a + z_b) * sd_d / target_pp) ** 2)
    else:
        p_t = 0.0 if mean_d != 0.0 else 1.0
        n_power = 0
    return {
        "n": n,
        "mean_diff_pp": round(mean_d * 100.0, 2),
        "sd_diff_pp": round(sd_d * 100.0, 2),
        "ci95_lo_pp": round((mean_d - t_crit * se) * 100.0, 2),
        "ci95_hi_pp": round((mean_d + t_crit * se) * 100.0, 2),
        "p_t_unadj": p_t,
        "p_sign_flip": _exact_sign_flip_pvalue(d),
        "sign_flip_exact": n <= 16,
        "n_needed_80pct_power_3pp": n_power,
    }
