"""Cyclic calibration and a small, capacity-matched consensus revision pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from sakshi.block_ptd.cyclic_phase import RING_ARMS, RingReviser, cubic_step, ring_jacobian


def calibrated_boundary():
    """Analytic pitchfork on the invariant synchronous line, checked numerically."""
    n, a, cubic = 8, .6, 1.
    zero = torch.zeros(n, dtype=torch.float64)
    trace = []
    for k in (.5, .595, .6, .605, .7, .85):
        eig = torch.linalg.eigvals(ring_jacobian(zero, a, cubic, k)).real.sort().values
        branch = math.sqrt(max(k - a, 0.) / cubic)
        high = torch.full_like(zero, branch)
        stable = torch.linalg.eigvals(ring_jacobian(high, a, cubic, k)).real.max()
        trace.append(dict(coupling=k, local_diagonal=-a, leading=float(eig[-1]), runner_up=float(eig[-2]),
                          positive_branch=branch, branch_leading=float(stable)))
    bifurcation = trace[2]
    assert abs(bifurcation["leading"]) < 1e-12 and bifurcation["runner_up"] < -.1
    slope = (trace[3]["leading"] - trace[1]["leading"]) / .01
    assert abs(slope - 1.) < 1e-10
    assert all(abs(row["leading"] - (row["coupling"] - a)) < 1e-12 for row in trace)

    k = .85
    branch = math.sqrt((k - a) / cubic)
    old = torch.stack((torch.full_like(zero, branch), torch.full_like(zero, -branch)))
    outcomes = {}
    for intervention, cut_ring in (("normal", None), ("cut", 0), ("sham", 1)):
        edge = torch.ones_like(old)
        if cut_ring is not None:
            edge[cut_ring, 0] = 0.
        z = old.clone()
        for _ in range(1200):
            z = cubic_step(z, 0., a, cubic, k, 1., edge)
        eig = torch.linalg.eigvals(ring_jacobian(zero, a, cubic, k, edge[0])).real.max()
        outcomes[intervention] = dict(target_magnitude=float(z[0].abs().mean()),
                                      target_null_spectral_abscissa=float(eig), edges_removed=int(cut_ring is not None))
    assert outcomes["cut"]["target_magnitude"] < 1e-6
    assert abs(outcomes["sham"]["target_magnitude"] - branch) < 1e-12
    return dict(trace=trace, cycle_length=n, derivative=slope, cubic_normal_form_coefficient=-cubic,
                cut_vs_sham=outcomes)


def ring_examples(rng, batch, size):
    old = rng.choice([-1., 1.], size=(batch, 2, 1)).repeat(size, axis=-1)
    changed = rng.integers(2, size=batch)
    target = old.copy()
    target[np.arange(batch), changed] *= -1.
    pulse = np.zeros_like(old)
    for b, ring in enumerate(changed):
        address = int(rng.integers(size))
        other = int(rng.integers(size))
        pulse[b, ring, address] = target[b, ring, address] * rng.uniform(1.15, 1.5)
        pulse[b, 1 - ring, other] = -old[b, 1 - ring, other] * rng.uniform(.06, .20)
    mask = np.arange(2)[None, :] == changed[:, None]
    return tuple(torch.tensor(x, dtype=torch.float32) for x in (old, pulse, target)), torch.from_numpy(mask)


def fingerprint(digest, tensors):
    for t in tensors:
        digest.update(str(tuple(t.shape)).encode())
        digest.update(t.numpy().tobytes())


@torch.inference_mode()
def score(model, seed):
    results, digest = {}, hashlib.sha256()
    for size in (6, 12, 24):
        rng = np.random.default_rng(np.random.SeedSequence([52813, seed, size]))
        (old, pulse, target), changed = ring_examples(rng, 128, size)
        fingerprint(digest, (old, pulse, target, changed))
        results[size] = {}
        for hold in (4 * size + 16, 12 * size + 16):
            state = model(old, pulse, size, 24, hold)
            signed = state * target
            revision = signed[changed]
            protected = signed[~changed]
            results[size][hold] = dict(
                revision=float((revision > 0.).float().mean()),
                retained=float((protected > 0.).float().mean()),
                margin_revision=float((revision > .1).float().mean()),
                margin_retained=float((protected > .1).float().mean()))
    return results, digest.hexdigest()


def train(arm, seed, steps):
    torch.manual_seed(seed)
    model = RingReviser(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.025)
    rng = np.random.default_rng(np.random.SeedSequence([93217, seed]))
    digest = hashlib.sha256()
    for _ in range(steps):
        size = int(rng.choice([4, 6, 8]))
        (old, pulse, target), changed = ring_examples(rng, 24, size)
        fingerprint(digest, (old, pulse, target, changed))
        state = model(old, pulse, size, 24, 4 * size + 16)
        loss = (F.softplus(-4. * state * target) * (1. + changed.unsqueeze(-1))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    results, held = score(model, seed)
    record = dict(arm=arm, seed=seed, steps=steps, train_hash=digest.hexdigest(), held_hash=held,
                  params=sum(p.numel() for p in model.parameters() if p.grad is not None), state_bytes=4,
                  quality=results)
    if arm in ("feedback_phase", "monostable"):
        a, ell, k, g = (float(v.detach()) for v in model.coefficients())
        record["unforced"] = dict(damping=a, cubic=ell, coupling=k, gain=g,
                                  local_diagonal_at_origin=-a, spectral_abscissa_at_origin=k-a)
    return record


def summarize(folder):
    cases, snapshots = {}, set()
    for file in folder.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        snapshots.add(row["source_commit"])
        row = row["metrics"]
        key = row["seed"], row["arm"]
        if key in cases:
            raise ValueError(f"Duplicate fit {key}")
        cases[key] = row
    seeds = sorted({seed for seed, _ in cases})
    if len(seeds) != 3 or set(cases) != {(s, a) for s in seeds for a in RING_ARMS} or len(snapshots) != 1:
        raise ValueError("Expected three paired ring cohorts from one source snapshot")
    for seed in seeds:
        for k in ("train_hash", "held_hash", "steps", "params", "state_bytes"):
            if len({cases[seed, a][k] for a in RING_ARMS}) != 1:
                raise ValueError(f"Unmatched {k} at seed {seed}")
    means, eigenvalues = {}, {}
    for arm in RING_ARMS:
        rows = [cases[s, arm] for s in seeds]
        means[arm] = {size: {h: {k: statistics.mean(r["quality"][size][h][k] for r in rows) for k in metrics}
                             for h, metrics in times.items()}
                      for size, times in rows[0]["quality"].items()}
        if "unforced" in rows[0]:
            eigenvalues[arm] = [r["unforced"] for r in rows]
    return dict(seeds=seeds, quality=means, fixed_point_diagnostics=eigenvalues)


@torch.inference_mode()
def replay_learned_rings(folder):
    """Check frozen weights with native equilibria and more time to deliver the pulse."""
    rows = sorted(folder.glob("*_feedback_phase.json"))
    if len(rows) != 3:
        raise ValueError("Expected the three feedback-phase fit records")
    results = {}
    for path in rows:
        row = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        seed, coeff = row["seed"], row["unforced"]
        a, cubic, k, gain = (coeff[name] for name in ("damping", "cubic", "coupling", "gain"))
        stability = k - a
        if stability <= 0.:
            raise ValueError(f"Seed {seed} has no nonzero synchronous equilibria")
        amplitude = math.sqrt(stability / cubic)
        report = {}
        for size in (6, 12, 24):
            rng = np.random.default_rng(np.random.SeedSequence([52813, seed, size]))
            (old, pulse, target), changed = ring_examples(rng, 128, size)
            hold = 12 * size + 16
            metrics = {}
            for start_name, start_value in (("common", .55), ("equilibrium", amplitude)):
                for pulse_length in (24, 96):
                    state = start_value * old
                    for _ in range(pulse_length):
                        state = cubic_step(state, pulse, a, cubic, k, gain)
                    for _ in range(hold):
                        state = cubic_step(state, 0., a, cubic, k, gain)
                    signed = state * target
                    metrics[f"{start_name}_{pulse_length}"] = dict(
                        revision=float((signed[changed] > 0.).float().mean()),
                        margin_revision=float((signed[changed] > .1).float().mean()),
                        margin_retained=float((signed[~changed] > .1).float().mean()))
            report[size] = metrics
        # Equal magnitude changes to off-diagonal gain around the fitted value.
        shift = 2. * stability
        duration = 8. / stability
        retention = {}
        for name, coupling in (("normal", k), ("subcritical", k - shift), ("sham", k + shift)):
            mu = coupling - a
            scale = math.exp(2. * mu * duration)
            final_sq = amplitude**2 * scale / (1. + cubic * amplitude**2 * (scale - 1.) / mu)
            retention[name] = dict(spectral_abscissa_at_origin=mu, target_magnitude=math.sqrt(final_sq))
        results[seed] = dict(native_amplitude=amplitude, revision=report, symmetric_gain_replay=retention)
    return dict(seeds=sorted(results), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("calibrate", "train", "summarize", "replay"))
    parser.add_argument("--arm", choices=RING_ARMS, default="feedback_phase")
    parser.add_argument("--seed", type=int, default=931)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists() or (args.command in ("summarize", "replay") and args.rows is None):
        parser.error("Provide valid settings and a fresh output")
    torch.set_num_threads(1)
    run = dict(calibrate=calibrated_boundary, train=lambda: train(args.arm, args.seed, args.steps),
               summarize=lambda: summarize(args.rows), replay=lambda: replay_learned_rings(args.rows))
    _save_json(args.output, dict(metrics=run[args.command](), slurm_job=os.environ.get("SLURM_JOB_ID"),
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
    print(args.output, flush=True)
