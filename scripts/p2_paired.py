"""Held-out CPU diagnostics for the paired P2-B campaign."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn import functional as F

from sakshi.block_ptd.tasks import (
    ANS_0, DIST0, EOS, QUERY, ROLE_0, VAL_0, _sample_combined_evidence,
    _sample_long_dwell_discrete, _sample_overwrite_conflict, _sample_role_binding,
    _sample_unseen_clock_dwell,
)


def contradictory_trials(seed, count, rumor_duration):
    """Pairs share a final rumor. Roles, bits and both class labels are balanced."""
    rng = np.random.default_rng(seed)
    samples = []
    for group in range(count // 4):
        role = group % 2
        other = int(rng.integers(2))
        gaps = rng.integers(DIST0, DIST0 + 4, size=(3, 24)).tolist()
        for value in (0, 1):
            for rumor in (0, 1):
                x = [*gaps[0], ROLE_0 + (1 - role), *([VAL_0 + other] * 6),
                     ROLE_0 + role, *([VAL_0 + value] * 6), *gaps[1],
                     ROLE_0 + role, VAL_0 + rumor, VAL_0 + rumor, *gaps[2], QUERY, ROLE_0 + role]
                dt = [1.] * len(x)
                start = 24 + 7 + 7 + 24 + 1
                dt[start:start + 2] = [rumor_duration] * 2
                label = rumor if 2 * rumor_duration >= 4.5 else value
                samples.append((x + [ANS_0 + label], dt + [1.], len(x) - 1, [ANS_0 + label, EOS],
                                value != rumor))
    xs, dts, queries, targets, conflicts = zip(*samples, strict=True)
    tensors = (torch.tensor(xs), torch.tensor(dts, dtype=torch.float32).unsqueeze(-1),
               torch.tensor(queries), torch.tensor(targets))
    mask = torch.tensor(conflicts)
    return {"conflict": tuple(t[mask] for t in tensors), "agreement": tuple(t[~mask] for t in tensors)}


def stress_splits(task, seed, count):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 519345]))
    if task == "long_dwell_discrete":
        return {f"dwell6_slots{n}": _sample_long_dwell_discrete(rng, count, 6, n) for n in (384, 768)}
    if task == "unseen_clock_dwell":
        return {f"mixed_slots{n}": _sample_unseen_clock_dwell(rng, count, n, "mixed_ood", 5.) for n in (256, 512)}
    if task == "role_binding":
        return {f"gap{n}": _sample_role_binding(rng, count, 4, n) for n in (64, 128)}
    if task == "overwrite_conflict":
        return {f"gap{n}": _sample_overwrite_conflict(rng, count, 4, n) for n in (64, 128)}
    if task == "combined_evidence":
        lengths = {f"gap_x{n}": _sample_combined_evidence(rng, count, gap_mult=n) for n in (64, 128)}
        for duration in (.9, 2.5):
            for kind, records in contradictory_trials(seed, count, duration).items():
                lengths[f"{kind}_dt{duration}"] = records
        return lengths
    raise ValueError(task)


def cpu_profile(args, device, build, phase_arguments, timed):
    import resource

    torch.manual_seed(args.seed)
    model = build(args.model, args.width, 4)
    x = torch.randint(DIST0, 16, (args.batch, args.length))
    dt = torch.ones((*x.shape, 1))
    valid = torch.ones_like(x, dtype=torch.bool)
    target = torch.randint(16, x.shape)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    @torch.inference_mode()
    def infer():
        model(x, dt_scale=dt, valid_mask=valid, **phase_arguments(model, "hard"))

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, dt_scale=dt, valid_mask=valid, **phase_arguments(model, "soft"))
        F.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
        optimizer.step()

    pre_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    model.eval()
    start = time.process_time()
    inference = timed(infer, args, device)
    inference["cpu_s_including_warmup"] = time.process_time() - start
    inference["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    model.train()
    start = time.process_time()
    training = timed(train_step, args, device)
    training["cpu_s_including_warmup"] = time.process_time() - start
    training["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    state = model.mixer.carried_state_floats(args.length)
    return dict(params=sum(p.numel() for p in model.parameters()),
                connected_params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                carried_state_values=state, process_peak_before_timing_kib=pre_rss,
                inference=inference, training=training)
