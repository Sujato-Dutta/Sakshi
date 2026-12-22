"""Paired cubic and piecewise restoration under identical null-space writes."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import platform
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from scipy.integrate import solve_ivp

from ptd_cyclic import ring_examples
from ptd_p19_suite import ROOT, _save_json
from ptd_p3 import NOISE_PERIOD, NOISE_SIGMA, fingerprints, fit_ring, impulses, score
from sakshi.block_ptd.null_phase import CLOCK, RingNullMemory, cubic_flow, piecewise_flow
from sakshi.block_ptd.tasks import _paired_summary


ARMS = ("null_phase", "piecewise")
SEEDS = tuple(range(1101, 1117))
NODES = 24
HOLD = 304
BATCH = 256
PULSES = 24


@torch.inference_mode()
def audit_flow():
    rng = np.random.default_rng(91278)
    x = torch.tensor(rng.uniform(-2.5, 2.5, 512), dtype=torch.float64)
    alpha = torch.tensor(rng.uniform(.05, 1.6, len(x)), dtype=x.dtype)
    beta = torch.tensor(rng.uniform(.05, 2., len(x)), dtype=x.dtype)
    alpha[:8] = 0.
    alpha[8:16] = .1
    beta[8:16] = 0.
    x[::47] = 0.
    durations = (0., 1e-7, .1, 2.4, 30.4)
    reference = solve_ivp(lambda _, state: alpha.numpy() * state - beta.numpy() * state**3,
                          (0., durations[-1]), x.numpy(), t_eval=durations, method="DOP853",
                          rtol=2e-13, atol=2e-14)
    if not reference.success:
        raise RuntimeError(reference.message)
    direct = torch.stack([cubic_flow(x, alpha, dt, beta=beta) for dt in durations])
    err = float((direct - torch.from_numpy(reference.y.T)).abs().max())
    composed = cubic_flow(cubic_flow(x, alpha, .1, beta=beta), alpha, 30.3, beta=beta)
    subdivision = float((composed - direct[-1]).abs().max())
    assert err < 1e-9 and subdivision < 1e-10

    well_radius = 1.4
    rate = torch.tensor(.4, dtype=x.dtype)
    beta_at_radius = rate / well_radius**2
    equilibria = torch.tensor([-well_radius, 0., well_radius], dtype=x.dtype)
    flow = lambda m: cubic_flow(m, rate, 1.2, beta=beta_at_radius)
    control = lambda m: piecewise_flow(m, rate, 1.2, amplitude=well_radius)
    match = (-2. * rate * 1.2).exp()
    slopes = {}
    for name, call in (("cubic", flow), ("piecewise", control)):
        torch.testing.assert_close(call(equilibria), equilibria)
        h = 1e-5
        derivatives = (call(equilibria + h) - call(equilibria - h)) / (2. * h)
        torch.testing.assert_close(derivatives[::2], match.expand(2), rtol=1e-8, atol=1e-8)
        slopes[name] = derivatives.tolist()
    near_boundary = torch.tensor([1e-4, .05, .25, .75, 1.], dtype=x.dtype)
    return dict(cases=len(x) * len(durations), ode_max_error=err, subdivision_max_error=subdivision,
                well_slopes=slopes, probe_state=near_boundary.tolist(),
                one_interval_cubic=cubic_flow(near_boundary, rate, 1.2).tolist(),
                one_interval_piecewise=piecewise_flow(near_boundary, rate, 1.2).tolist())


def _noise_pair(seed, old):
    rng = np.random.default_rng(np.random.SeedSequence([64417, seed]))
    means = impulses(rng, old, HOLD)
    rng = np.random.default_rng(np.random.SeedSequence([69087, seed]))
    heterogeneous = {}
    independent = {}
    for tick, mean in means.items():
        node = torch.tensor(rng.normal(0., NOISE_SIGMA, size=old.shape), dtype=old.dtype)
        independent[tick] = node
        centered = node.double() - node.double().mean(-1, keepdim=True)
        heterogeneous[tick] = mean.double() + centered
    max_projection_difference = max(float((heterogeneous[tick].mean(-1, keepdim=True) - mean).abs().max())
                                    for tick, mean in means.items())
    return means, heterogeneous, independent, max_projection_difference


@torch.inference_mode()
def evaluate_pair(models, seed):
    rng = np.random.default_rng(np.random.SeedSequence([954829, seed]))
    (old, pulse, expected), changed = ring_examples(rng, BATCH, NODES)
    common, heterogeneous, independent, difference = _noise_pair(seed, old)
    assert difference < 1e-12
    digest = hashlib.sha256()
    fingerprints(digest, old, pulse, expected, changed, *common.values(), *heterogeneous.values(), *independent.values())
    # Post-switch boundary probe: a destabilizing kick and a partial reversal,
    # defined relative to the true sign and shared by both arms.
    cancel = {HOLD - NOISE_PERIOD: -1.13 * expected[..., :1], HOLD: .55 * expected[..., :1]}
    regimes = dict(clean={}, shared=common, independent=independent, opposite_kicks=cancel)
    results = {}
    for arm, model in models.items():
        outputs = {key: model(old, pulse, PULSES, HOLD, disturbances=noise) for key, noise in regimes.items()}
        # Isolate the projection test from amplification of roundoff near a basin boundary.
        model64 = deepcopy(model).double()
        shared64 = {tick: x.double() for tick, x in common.items()}
        reference = model64(old.double(), pulse.double(), PULSES, HOLD, disturbances=shared64)
        outputs["equal_projection"] = model64(old.double(), pulse.double(), PULSES, HOLD, disturbances=heterogeneous)
        torch.testing.assert_close(reference, outputs["equal_projection"], atol=1e-10, rtol=1e-10)
        results[arm] = {key: score(value, expected, changed) for key, value in outputs.items()}
        _, writes = model(old, pulse, PULSES, HOLD, return_acceptance=True)
        results[arm]["write_acceptance"] = dict(reliable=float(writes.squeeze(-1)[changed].mean()),
                                                weak=float(writes.squeeze(-1)[~changed].mean()))
    return dict(held_sha256=digest.hexdigest(), max_projection_difference=difference, arms=results)


def _models(parameter_rows):
    models = {name: RingNullMemory(name).eval() for name in ARMS}
    with torch.no_grad():
        for name, model in models.items():
            model.cells.copy_(torch.tensor(parameter_rows[name]))
    return models


def summarize(rows, mode):
    def balanced(seed, arm, noise):
        scores = seed[mode]["arms"][arm][noise]
        return .5 * (scores["margin_revision"] + scores["margin_protected"])

    results = {}
    for noise in ("clean", "shared", "equal_projection", "independent", "opposite_kicks"):
        values = {arm: [balanced(row, arm, noise) for row in rows] for arm in ARMS}
        outcomes = {arm: {metric: statistics.mean(row[mode]["arms"][arm][noise][metric] for row in rows)
                          for metric in ("revision", "protected", "margin_revision", "margin_protected")}
                    for arm in ARMS}
        results[noise] = dict(mean_balanced={arm: statistics.mean(x) for arm, x in values.items()}, means=outcomes,
                              cubic_minus_piecewise=_paired_summary(values["null_phase"], values["piecewise"], m_family=1))
    return results


@torch.inference_mode()
def profile():
    rates = torch.full((4096,), .4, dtype=torch.float32)
    m = torch.linspace(-1., 1., len(rates))
    count = 304

    def one():
        return cubic_flow(m, rates, count * CLOCK)

    def stepped():
        result = m
        for _ in range(count):
            result = cubic_flow(result, rates, CLOCK)
        return result

    def simpler():
        return piecewise_flow(m, rates, count * CLOCK)

    torch.testing.assert_close(one(), stepped(), rtol=5e-5, atol=5e-6)

    def timing(fn, repeats=25):
        for _ in range(3):
            fn()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000.)
        return statistics.median(samples)

    known = _models(dict.fromkeys(ARMS, [1., .3, 2., 1.]))
    rng = np.random.default_rng(28912)
    (old, pulse, _), _ = ring_examples(rng, 64, NODES)
    common, *_ = _noise_pair(401, old)
    return dict(coords=len(m), updates=count,
                scalar_ms=dict(cubic=timing(one), cubic_subdivided=timing(stepped), piecewise=timing(simpler)),
                ring_ms={arm: dict(clean=timing(lambda: model(old, pulse, PULSES, HOLD)),
                                    shared=timing(lambda: model(old, pulse, PULSES, HOLD, disturbances=common)))
                         for arm, model in known.items()})


def run(frozen_rows, steps):
    audits = audit_flow()
    weights = sorted(frozen_rows.glob("*_ring_null_phase.json"))
    if len(weights) != 12:
        raise ValueError("Use the 12 frozen P3-B NS-PTD grounding rows")
    signatures = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in weights}
    source = [json.loads(p.read_text(encoding="utf-8"))["metrics"] for p in weights]
    if [r["seed"] for r in source] != list(range(1001, 1013)):
        raise ValueError("Frozen fixtures must be seeds 1001–1012")
    rows = []
    for index, seed in enumerate(SEEDS):
        frozen = source[index % len(source)]
        shared = _models(dict.fromkeys(ARMS, frozen["weights"]))
        learned = {name: fit_ring(name, seed, steps) for name in ARMS}
        for key in ("params", "steps", "state_budget_bytes", "train_sha256", "held_sha256"):
            if len({row[key] for row in learned.values()}) != 1:
                raise RuntimeError(f"Unpaired {key} in seed {seed}")
        trained = _models({arm: row["weights"] for arm, row in learned.items()})
        rows.append(dict(seed=seed, original_seed=frozen["seed"], fitted=learned,
                         frozen=evaluate_pair(shared, seed), separately_trained=evaluate_pair(trained, seed)))
        print(f"Completed paired seed {seed}", flush=True)
    return dict(seeds=SEEDS, steps=steps, benchmark=dict(nodes=NODES, hold=HOLD, pulses=PULSES, batch=BATCH,
                interval=NOISE_PERIOD, noise_sd=NOISE_SIGMA, metric="mean of revision and retention at margin 0.1"),
                primary="frozen/shared", frozen_p3_inputs=signatures, audit=audits, profile=profile(),
                results={target: summarize(rows, target) for target in ("frozen", "separately_trained")}, rows=rows)


@torch.inference_mode()
def replay_bursts(frozen_rows, archived):
    """Vary transient impulse size and timing without refitting either model."""
    source = archived["metrics"]
    rows = []
    gaps = (1, 4, 12, 36)
    for seed_row in source["rows"]:
        seed = seed_row["seed"]
        fixture = frozen_rows / f'{seed_row["original_seed"]}_ring_null_phase.json'
        raw = fixture.read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["frozen_p3_inputs"][fixture.name]:
            raise ValueError("The replay requires the original frozen grounding policies")
        frozen = json.loads(raw)["metrics"]["weights"]
        learned = {arm: seed_row["fitted"][arm]["weights"] for arm in ARMS}
        rng = np.random.default_rng(np.random.SeedSequence([687061, seed]))
        (old, pulse, expected), changed = ring_examples(rng, BATCH, NODES)
        shape = (*old.shape[:-1], 1)
        first = torch.tensor(rng.uniform(.6, 1.45, size=shape) * rng.choice([-1., 1.], size=shape), dtype=old.dtype)
        second = -first * torch.tensor(rng.uniform(.25, .95, size=shape), dtype=old.dtype)
        row = dict(seed=seed)
        for mode, params in (("frozen", dict.fromkeys(ARMS, frozen)), ("separately_trained", learned)):
            models = _models(params)
            row[mode] = {}
            for gap in gaps:
                perturbation = {HOLD - 12 - gap: first, HOLD - 12: second}
                row[mode][str(gap)] = {arm: score(model(old, pulse, PULSES, HOLD, disturbances=perturbation),
                                              expected, changed) for arm, model in models.items()}
        rows.append(row)
    aggregate = {}
    for mode in ("frozen", "separately_trained"):
        aggregate[mode] = {}
        for gap in gaps:
            values = {}
            for arm in ARMS:
                cases = [row[mode][str(gap)][arm] for row in rows]
                values[arm] = [.5 * (x["margin_revision"] + x["margin_protected"]) for x in cases]
            aggregate[mode][str(gap)] = dict(mean_balanced={arm: statistics.mean(x) for arm, x in values.items()},
                                           cubic_minus_piecewise=_paired_summary(values["null_phase"], values["piecewise"], m_family=4))
    return dict(seeds=source["seeds"], first_magnitude=[.6, 1.45], correction_fraction=[.25, .95],
                signed_kicks_are_random=True, hold_after_second_kick=12, results=aggregate, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--replay", type=Path, help="Run the burst replay with frozen weights from a completed comparison")
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Use positive steps and a fresh output path")
    torch.set_num_threads(1)
    inputs = (Path(__file__), Path(__file__).with_name("ptd_p3.py"), ROOT / "src/sakshi/block_ptd/null_phase.py")
    replay_bytes = args.replay.read_bytes() if args.replay else None
    record = dict(platform=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                  source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  replay_sha256=hashlib.sha256(replay_bytes).hexdigest() if replay_bytes else None,
                  metrics=replay_bursts(args.frozen_rows, json.loads(replay_bytes)) if replay_bytes else run(args.frozen_rows, args.steps))
    _save_json(args.output, record)
    print(args.output, flush=True)
