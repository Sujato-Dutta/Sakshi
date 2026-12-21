"""P3 known-graph audit, fit, paired summaries and standalone timing."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from ptd_cyclic import ring_examples
from ptd_p19_suite import ROOT, _save_json
from ptd_support import MODES, LEVELS, evaluate as score_support, fit as fit_support, update_hash
from sakshi.block_ptd.null_phase import NULL_ARMS, RingNullMemory, SupportEquilibrium
from sakshi.block_ptd.null_space import directed_equilibrium, revise_invertible
from sakshi.block_ptd.support_tasks import sample_support
from sakshi.block_ptd.tasks import _paired_summary


NOISE_SIGMA = .24
NOISE_PERIOD = 12


def audit():
    rng = np.random.default_rng(98104)
    error = 0.
    for edit in range(1000):
        w = rng.random((8, 8)) * (rng.random((8, 8)) < .4)
        w = w / (1. + w.sum(axis=1, keepdims=True))
        d, v = rng.choice([0., .25, 1.], size=8), rng.normal(size=8)
        j = edit % 8
        fresh_d, fresh_v = rng.choice([0., .3, 1.]), rng.normal()
        estimate = revise_invertible(w, d, v, j, fresh_d, fresh_v)
        d[j], v[j] = fresh_d, fresh_v
        reference = np.linalg.solve(np.eye(len(d)) - (1. - d[:, None]) * w, d * v)
        error = max(error, float(np.max(np.abs(estimate - reference))))
    assert error < 1e-12

    w = np.zeros((48, 48))
    for offset in (0, 24):
        indices = np.arange(24)
        w[offset + indices, offset + (indices - 1) % 24] = 1.
    old = np.repeat([.55, -.55], 24)
    d = np.zeros(48)
    initial = directed_equilibrium(w, d, old)
    d[0] = 1.
    new = old.copy()
    new[0] = -.8
    once = directed_equilibrium(w, d, new)
    revised = once.reproject(old)
    a = np.eye(48) - (1. - d[:, None]) * w
    np.testing.assert_allclose(a @ revised, d * new, atol=1e-12)
    np.testing.assert_allclose(a @ once.right, 0., atol=1e-12)
    np.testing.assert_allclose(once.left.T @ a, 0., atol=1e-12)
    np.testing.assert_allclose(once.left.T @ once.right, np.eye(once.nullity), atol=1e-12)
    np.testing.assert_allclose(revised[24:], -.55, atol=1e-12)
    d[24] = 1.
    twice = directed_equilibrium(w, d, new)
    assert [initial.nullity, once.nullity, twice.nullity] == [2, 1, 0]
    np.testing.assert_allclose(initial.reproject(revised), revised, atol=1e-12)
    unsupported = directed_equilibrium(w, np.zeros(48), old, allow_memory=np.zeros(48, bool))
    assert unsupported.nullity == 2 and not unsupported.reproject(old).any()
    try:
        revise_invertible(w, d, new, 0, 0., new[0])
    except np.linalg.LinAlgError:
        pass
    else:
        raise AssertionError("Rank change was accepted by the full-rank update")

    w = np.eye(18)
    w[2:] = 0.
    w[2:, :2] = .5
    d = np.zeros(18)
    d[0] = 1.
    before = np.array([.5, -.5, *([0.] * 16)])
    known = before.copy()
    known[0] = -.5
    eq = directed_equilibrium(w, d, known)
    nearest = eq.particular + eq.right @ np.linalg.lstsq(eq.right, before - eq.particular, rcond=None)[0]
    directed = eq.reproject(before)
    np.testing.assert_allclose([nearest[1], directed[1]], [.3, -.5])
    return dict(random_edits=1000, max_edit_error=error, ring_nullities=[initial.nullity, once.nullity, twice.nullity],
                ring_residual=float(np.max(np.abs(a @ revised - np.eye(48)[0] * new[0]))),
                protected_source=dict(nearest_projection=float(nearest[1]), directed=float(directed[1])))


def impulses(rng, old, hold):
    shape = (*old.shape[:-1], 1)
    return {tick: torch.tensor(rng.normal(0., NOISE_SIGMA, size=shape), dtype=old.dtype)
            for tick in range(NOISE_PERIOD, hold + 1, NOISE_PERIOD)}


def fingerprints(digest, *fields):
    for field in fields:
        digest.update(str(tuple(field.shape)).encode())
        digest.update(field.numpy().tobytes())


def score(output, target, changed):
    s = output * target
    return dict(revision=float((s[changed] > 0.).float().mean()),
                protected=float((s[~changed] > 0.).float().mean()),
                margin_revision=float((s[changed] > .1).float().mean()),
                margin_protected=float((s[~changed] > .1).float().mean()))


@torch.inference_mode()
def ring_evaluate(model, seed):
    results, digest = {}, hashlib.sha256()
    for n in (6, 12, 24):
        rng = np.random.default_rng(np.random.SeedSequence([52813, seed, n]))
        (old, cue, truth), revised = ring_examples(rng, 128, n)
        fingerprints(digest, old, cue, truth, revised)
        results[n] = {}
        for hold in (4 * n + 16, 12 * n + 16):
            noise = impulses(np.random.default_rng(np.random.SeedSequence([41192, seed, n, hold])), old, hold)
            fingerprints(digest, *noise.values())
            result = {name: score(model(old, cue, 24, hold, disturbances=condition), truth, revised)
                      for name, condition in (("clean", {}), ("noise", noise))}
            if model.arm != "recurrent_gnn":
                _, accept = model(old, cue, 24, hold, return_acceptance=True)
                result["write_acceptance"] = dict(reliable=float(accept.squeeze(-1)[revised].mean()),
                                                   weak=float(accept.squeeze(-1)[~revised].mean()))
            results[n][hold] = result
    return results, digest.hexdigest()


def fit_ring(arm, seed, steps):
    torch.manual_seed(seed)
    model = RingNullMemory(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.025)
    rng = np.random.default_rng(np.random.SeedSequence([93217, seed]))
    noise_rng = np.random.default_rng(np.random.SeedSequence([68844, seed]))
    digest = hashlib.sha256()
    start = time.perf_counter()
    for step in range(steps):
        n = int(rng.choice([4, 6, 8]))
        (old, cue, target), revised = ring_examples(rng, 24, n)
        hold = 4 * n + 16
        noise = impulses(noise_rng, old, hold) if step % 2 else {}
        fingerprints(digest, old, cue, target, revised, *noise.values())
        after = model(old, cue, 24, hold, disturbances=noise)
        write = model(old, cue, 24, 0)
        weights = 1. + revised.unsqueeze(-1)
        loss = ((F.softplus(-4. * after * target) + .25 * F.softplus(-4. * write * target)) * weights).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter() - start
    model.eval()
    results, held_hash = ring_evaluate(model, seed)
    return dict(task="ring", arm=arm, seed=seed, steps=steps, train_sha256=digest.hexdigest(), held_sha256=held_hash,
                params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                state_budget_bytes=4, convergence="exact ring reduction" if arm != "recurrent_gnn" else "local recurrence",
                training_seconds=elapsed, weights=model.cells.detach().tolist(), result=results)


def fit_dag(arm, seed, steps):
    if arm == "recurrent_gnn":
        record = fit_support(arm, seed, steps)
        return {**record, "task": "dag", "result": record["results"]}
    torch.manual_seed(seed)
    model = SupportEquilibrium()
    opt = torch.optim.AdamW(model.parameters(), lr=.012)
    rng = np.random.default_rng(np.random.SeedSequence([99315, seed]))
    train_hash, held_hash = hashlib.sha256(), hashlib.sha256()
    start = time.perf_counter()
    for step in range(steps):
        depth = int(rng.integers(2, 6))
        graph = sample_support(rng, 12, depth, MODES[step % len(MODES)])
        update_hash(train_hash, graph)
        active = graph.depth > 0
        logits = model(graph.parents, graph.edge, graph.update)[active]
        weights = 1. + (graph.prior[active] != graph.target[active]).any(-1, keepdim=True)
        loss = (F.binary_cross_entropy_with_logits(logits, graph.target[active].float(), reduction="none") * weights).sum() / (2 * weights.sum())
        prior_roots = graph.prior & (graph.depth == 0).unsqueeze(-1)
        pre = model(graph.parents, graph.edge, prior_roots)[active]
        loss = loss + .25 * F.binary_cross_entropy_with_logits(pre, graph.prior[active].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start
    result = {}
    with torch.inference_mode():
        for i, mode in enumerate(MODES):
            result[mode] = {}
            for depth in LEVELS:
                rng_eval = np.random.default_rng(np.random.SeedSequence([57713, seed, i, depth]))
                graph = sample_support(rng_eval, 48, depth, mode, audit=True)
                update_hash(held_hash, graph)
                hit = ((model(graph.parents, graph.edge, graph.update) >= 0.) == graph.target).all(-1)
                changed = (graph.prior != graph.target).any(-1)
                nonroot = graph.depth > 0
                masks = dict(all=nonroot, revision=nonroot & changed, redundant=nonroot & graph.downstream & ~changed,
                             unrelated=nonroot & ~graph.downstream,
                             conflict_resolution=nonroot & graph.prior.all(-1) & ~graph.target.all(-1))
                result[mode][depth] = {name: float(hit[mask].float().mean()) for name, mask in masks.items() if mask.any()}
    return dict(task="dag", arm=arm, seed=seed, steps=steps, train_sha256=train_hash.hexdigest(),
                held_sha256=held_hash.hexdigest(), training_seconds=elapsed,
                params=sum(p.numel() for p in model.parameters()), nullity=0, result=result)


def summarize(folder):
    data, snapshots = {}, set()
    for file in folder.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        snapshots.add(row["source_commit"])
        row = row["metrics"]
        key = row["seed"], row["task"], row["arm"]
        if key in data:
            raise ValueError(f"Duplicate fit {key}")
        data[key] = row
    seeds = sorted({key[0] for key in data})
    arms = dict(ring=NULL_ARMS, dag=("equilibrium", "recurrent_gnn"))
    if len(seeds) < 3 or set(data) != {(s, t, a) for s in seeds for t, names in arms.items() for a in names} or len(snapshots) != 1:
        raise ValueError("Expected complete paired runs from a single source snapshot")
    for seed in seeds:
        for task, names in arms.items():
            for field in ("train_sha256", "held_sha256", "steps"):
                if len({data[seed, task, arm][field] for arm in names}) != 1:
                    raise ValueError(f"Unpaired {task} {field} at {seed}")
    ring, dag = {}, {}
    for arm in arms["ring"]:
        ring[arm] = {}
        rows = [data[s, "ring", arm]["result"] for s in seeds]
        for n, horizons in rows[0].items():
            ring[arm][n] = {hold: {regime: {key: statistics.mean(row[n][hold][regime][key] for row in rows) for key in stat}
                                  for regime, stat in scores.items()} for hold, scores in horizons.items()}
    for arm in arms["dag"]:
        rows = [data[s, "dag", arm]["result"] for s in seeds]
        dag[arm] = {mode: {depth: {key: statistics.mean(r[mode][depth][key] for r in rows) for key in scores if key != "extended"}
                           for depth, scores in depths.items()} for mode, depths in rows[0].items()}

    def primary(row):
        values = row["result"]["24"]["304"]["noise"]
        return .5 * (values["margin_revision"] + values["margin_protected"])

    paired = _paired_summary([primary(data[s, "ring", "null_phase"]) for s in seeds],
                             [primary(data[s, "ring", "continuous"]) for s in seeds], m_family=1)
    return dict(seeds=seeds, ring=ring, dag=dag, phase_vs_continuous_primary=paired,
                primary=dict(nodes=24, silent_updates=304, noise_sigma=NOISE_SIGMA, interval=NOISE_PERIOD))


@torch.inference_mode()
def profile(folder, seed):
    timings = {}
    for arm in NULL_ARMS:
        record = json.loads((folder / f"{seed}_ring_{arm}.json").read_text())["metrics"]
        model = RingNullMemory(arm).eval()
        model.cells.copy_(torch.tensor(record["weights"]))
        (old, pulse, target), revised = ring_examples(np.random.default_rng(934), 64, 24)
        for _ in range(3):
            model(old, pulse, 24, 304)
        values = []
        for _ in range(15):
            start = time.perf_counter()
            output = model(old, pulse, 24, 304)
            values.append((time.perf_counter() - start) * 1000.)
        timings[arm] = dict(median_ms=statistics.median(values), quality=score(output, target, revised),
                            policy_and_solver_included=True)
    return dict(seed=seed, ring_size=24, batch=64, timings=timings)


@torch.inference_mode()
def replay_noise(folder):
    """Compare shared-mode and independent-node disturbances on frozen fits."""
    results = {}
    for path in sorted(folder.glob("*_ring_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        arm, seed = record["arm"], record["seed"]
        if arm not in ("continuous", "null_phase"):
            continue
        model = RingNullMemory(arm).eval()
        model.cells.copy_(torch.tensor(record["weights"]))
        rng = np.random.default_rng(np.random.SeedSequence([52813, seed, 24]))
        (old, cue, target), revised = ring_examples(rng, 128, 24)
        common = impulses(np.random.default_rng(np.random.SeedSequence([41192, seed, 24, 304])), old, 304)
        iid_rng = np.random.default_rng(np.random.SeedSequence([319932, seed]))
        independent = {tick: torch.tensor(iid_rng.normal(0., NOISE_SIGMA, size=old.shape), dtype=old.dtype)
                       for tick in common}
        cases = {name: score(model(old, cue, 24, 304, disturbances=pulse), target, revised)
                 for name, pulse in (("common_mode", common), ("independent_nodes", independent))}
        assert cases["common_mode"] == record["result"]["24"]["304"]["noise"]
        results.setdefault(seed, {})[arm] = cases
    if not results or any(len(group) != 2 for group in results.values()):
        raise ValueError("Use a complete paired ring cohort")
    means = {arm: {noise: {key: statistics.mean(r[arm][noise][key] for r in results.values())
                           for key in ("margin_revision", "margin_protected")}
                   for noise in ("common_mode", "independent_nodes")}
             for arm in ("continuous", "null_phase")}
    return dict(seeds=sorted(results), ring_size=24, sd_per_node=NOISE_SIGMA, per_seed=results, means=means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "fit", "summarize", "profile", "replay"))
    parser.add_argument("--task", choices=("ring", "dag"), default="ring")
    parser.add_argument("--arm", choices=NULL_ARMS, default="equilibrium")
    parser.add_argument("--seed", type=int, default=971)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists() or (args.command in ("summarize", "profile", "replay") and args.rows is None):
        parser.error("Provide valid settings and a fresh output")
    if args.task == "dag" and args.arm not in ("equilibrium", "recurrent_gnn"):
        parser.error("DAGs have zero nullity here, so fit the shared equilibrium once")
    torch.set_num_threads(1)
    fitters = dict(ring=fit_ring, dag=fit_dag)
    runner = dict(audit=audit, fit=lambda: fitters[args.task](args.arm, args.seed, args.steps),
                  summarize=lambda: summarize(args.rows), profile=lambda: profile(args.rows, args.seed),
                  replay=lambda: replay_noise(args.rows))
    _save_json(args.output, dict(metrics=runner[args.command](), slurm_job=os.environ.get("SLURM_JOB_ID"),
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
    print(args.output, flush=True)
