"""P4-A ownership discovery on observed ring and weighted directed responses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from ptd_p3_routing import TransitionRouter
from sakshi.block_ptd.memory_ownership import MemoryFactors, OwnershipRouter
from sakshi.block_ptd.null_phase import cubic_flow, piecewise_flow
from sakshi.block_ptd.null_space import directed_equilibrium
from sakshi.block_ptd.tasks import _paired_summary


class Probes(NamedTuple):
    stimulus: torch.Tensor
    immediate: torch.Tensor
    steady: torch.Tensor
    quality: torch.Tensor
    source: torch.Tensor
    right: torch.Tensor
    left: torch.Tensor
    prior: torch.Tensor
    pulse: torch.Tensor
    expected: torch.Tensor
    protected: torch.Tensor
    revision: torch.Tensor
    disturbance: torch.Tensor


def sample(rng, batch, sizes, count, *, directed, audit=False):
    rows = []
    k, sources = len(sizes), sum(sizes)
    n = sources + (2 * k if directed else 0)
    for _ in range(batch):
        w, right, left = np.zeros((n, n)), np.zeros((n, k)), np.zeros((n, k))
        start = 0
        parent = np.arange(n)
        for mode, size in enumerate(sizes):
            nodes = np.arange(start, start + size)
            authority = .40 / size + .60 * rng.dirichlet(np.full(size, .8)) if directed else np.full(size, 1. / size)
            parent[nodes] = np.roll(nodes, 1)
            if directed:
                w[np.ix_(nodes, nodes)] = .68 * np.eye(size) + .32 * authority[None, :]
            else:
                w[nodes, parent[nodes]] = 1.
            right[nodes, mode], left[nodes, mode] = 1., authority
            start += size
        for node in range(sources, n):
            parents = rng.choice(node, size=int(rng.integers(2, min(4, node) + 1)), replace=False)
            w[node, parents] = rng.dirichlet(np.ones(len(parents)))
            right[node] = w[node] @ right
        if audit:
            equation = np.eye(n) - w
            assert np.abs(equation @ right).max() < 1e-12
            assert np.abs(left.T @ equation).max() < 1e-12
            assert np.max(np.abs(left.T @ right - np.eye(k))) < 1e-12

        x = rng.choice([-1., 1.], (count, n))
        q = rng.integers(0, 2, size=count)
        if directed:
            y = x @ w.T + rng.normal(size=x.shape) * np.where(q[:, None], .08, .29)
        else:
            flip = rng.random(x.shape) < np.where(q[:, None], .06, .43)
            y = .65 * x + .35 * x[:, parent] * np.where(flip, -1., 1.)
        z = (x @ left) @ right.T + rng.normal(size=x.shape) * np.where(q[:, None], .07, .24)

        sign = rng.choice([-1., 1.], size=k)
        changed = int(rng.integers(k))
        target = sign.copy()
        target[changed] *= -1.
        pulse = np.zeros(n)
        changed_source = int(rng.choice(np.flatnonzero(left[:, changed])))
        pulse[changed_source] = target[changed] * rng.uniform(1.15, 1.5)
        if k > 1:
            other = (changed + int(rng.integers(1, k))) % k
            unrelated_source = int(rng.choice(np.flatnonzero(left[:, other])))
            pulse[unrelated_source] = -sign[other] * rng.uniform(.06, .20)
        actual, updated = right @ sign, right @ target
        revision = (np.sign(actual) != np.sign(updated)) & (np.abs(updated) > .1)
        protected = (left.sum(1) > 0.) & (left[:, changed] == 0.)
        perm = rng.permutation(n)
        rows.append((x[:, perm], y[:, perm], z[:, perm], q, (left[perm] > 0.), right[perm], left[perm],
                     actual[perm], pulse[perm], updated[perm], protected[perm], revision[perm],
                     rng.normal(size=(n, 8))[perm]))
    return Probes(*(torch.as_tensor(np.stack(field), dtype=torch.float32) for field in zip(*rows, strict=True)))


def fit(seed, steps, *, intervention, uniform=False):
    torch.manual_seed(seed)
    model = OwnershipRouter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03, weight_decay=0.)
    rng = np.random.default_rng(np.random.SeedSequence([234981, seed]))
    digest = hashlib.sha256()
    for step in range(steps):
        directed = step % 2 == 0
        sizes = rng.integers(3, 7, size=2 + step % 3 % 2).tolist()
        probes = sample(rng, 12, sizes, 32, directed=directed)
        for tensor in probes:
            digest.update(tensor.numpy().tobytes())
        x, z, fingerprints, source_logits = model.prepare(*(value[:, :24] for value in probes[:4]))
        right, left = model.estimate(x, z, probes.source, uniform=uniform)
        factors = MemoryFactors(right, left, None)
        true = probes.source.sum(-1) > 0.
        same = probes.source @ probes.source.transpose(-1, -2) > 0.
        pair = true.unsqueeze(-1) & true.unsqueeze(-2)
        locality = model.membership_logits(fingerprints.unsqueeze(-2), fingerprints.unsqueeze(-3))
        groups = F.binary_cross_entropy_with_logits(locality[pair], same[pair].float())
        ownership = F.binary_cross_entropy_with_logits(source_logits, true.float()) + groups

        observed = probes.steady[:, 24:].transpose(-1, -2)
        predicted = factors.lift(factors.extract(probes.stimulus[:, 24:].transpose(-1, -2)))
        task = F.mse_loss(predicted, observed)
        identity = torch.eye(right.size(-1))
        consistency = (factors.extract(right) - identity).square().mean()
        loss = task + ownership + consistency
        if intervention:
            delta = probes.disturbance
            expected = probes.right @ (probes.left.transpose(-1, -2) @ delta)
            loss = loss + 2. * F.mse_loss(factors.lift(factors.extract(delta)), expected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), digest.hexdigest()


def edge_factors(scores, *, global_assignment):
    parent = (linear_sum_assignment(scores.numpy(), maximize=True)[1] if global_assignment
              else scores.argmax(-1).numpy())
    n = len(parent)
    w = np.eye(n)[parent]
    eq = directed_equilibrium(w, np.zeros(n), np.zeros(n))
    right, left = (torch.as_tensor(a, dtype=scores.dtype) for a in (eq.right, eq.left))
    groups = torch.where(left.sum(-1) > 0., left.argmax(-1), -1)
    return MemoryFactors(right, left, groups)


def edit(factors, prior, cue, gate, flow):
    state = factors.extract(.55 * prior[:, None])
    if state.numel() == 0:
        return prior * 0.
    valid = factors.groups >= 0
    grounded = (cue.abs() >= 1.5 * gate[0].sigmoid()) & valid
    value = (cue * (1. + 2. * gate[2].sigmoid() + .3 * gate[3].sigmoid())).tanh()
    alpha = .08 + .6 * gate[3].sigmoid()
    address = F.one_hot(factors.groups.clamp_min(0), state.size(-2)).to(state) * grounded[:, None]
    writes = address.sum(dim=0).unsqueeze(-1)
    average = address.T @ value[:, None] / writes.clamp_min(1.)
    switched = torch.where(writes > 0., average, flow(state, alpha, 2.4))
    # Solve the released equilibrium first. Exact factor restoration then preserves its complement.
    return factors.restore(factors.lift(switched), lambda m: flow(m, alpha, 30.4)).squeeze(-1)


def measure(factors, scene, gate):
    true_source = scene.source.sum(-1) > 0.
    candidates = factors.groups >= 0
    same = scene.source @ scene.source.T > 0.
    assigned = factors.groups[:, None] == factors.groups[None, :]
    exact = torch.equal(candidates, true_source) and torch.equal(assigned[true_source][:, true_source], same[true_source][:, true_source])
    perturbation = scene.disturbance
    predicted = factors.lift(factors.extract(perturbation))
    target = scene.right @ (scene.left.T @ perturbation)
    source_error = (predicted - target)[true_source].square().mean()
    descendant = ~true_source
    result = dict(partition_exact=float(exact), count_exact=float(factors.right.size(-1) == scene.left.size(-1)),
                  source_accuracy=float((candidates == true_source).float().mean()),
                  intervention_mse=float((predicted - target).square().mean()),
                  source_response_mse=float(source_error))
    if descendant.any():
        result["descendant_authority"] = float(factors.left[descendant].sum() / max(1, factors.left.size(-1)))
        result["descendant_response_mse"] = float((predicted - target)[descendant].square().mean())
    for name, flow in (("cubic", cubic_flow), ("piecewise", piecewise_flow)):
        start = time.perf_counter()
        prediction = edit(factors, scene.prior, scene.pulse, gate, flow)
        result[f"{name}_revision_ms"] = (time.perf_counter() - start) * 1000.
        hit = prediction * scene.expected.sign() > .1
        result[f"{name}_revision"] = float(hit[scene.revision.bool()].float().mean())
        if scene.protected.any():
            result[f"{name}_protected"] = float(hit[scene.protected.bool()].float().mean())
    if factors.right.size(-1):
        result["biorthogonality_max_error"] = float((factors.extract(factors.right) - torch.eye(factors.right.size(-1))).abs().max())
    return result


@torch.inference_mode()
def evaluate(models, edge, seed, gate, samples):
    cases = dict(ring_short=([24, 24], 12, False), ring_24=([24, 24], 24, False), ring_48=([24, 24], 48, False),
                 directed_24=([6, 7, 8], 24, True), directed_48=([6, 7, 8], 48, True),
                 unseen_1=([9], 24, True), unseen_4=([5, 6, 7, 8], 24, True), unseen_5=([4, 5, 6, 7, 8], 24, True))
    reports, hash_data = {}, hashlib.sha256()
    for index, (case, (sizes, count, directed)) in enumerate(cases.items()):
        rng = np.random.default_rng(np.random.SeedSequence([254761, seed, index]))
        probes = sample(rng, samples, sizes, count, directed=directed, audit=True)
        for x in probes:
            hash_data.update(x.numpy().tobytes())
        one_step = probes.immediate if directed else (probes.immediate - .65 * probes.stimulus) / .35
        start = time.perf_counter()
        scores = edge.scores(probes.stimulus, one_step, probes.quality)
        score_ms = (time.perf_counter() - start) * 1000. / samples
        names = ("edge", "global_assignment", *models, "oracle")
        rows = {name: [] for name in names}
        for i, data in enumerate(zip(*probes, strict=True)):
            scene = Probes(*data)
            for name in names:
                start = time.perf_counter()
                if name in ("edge", "global_assignment"):
                    factors = edge_factors(scores[i], global_assignment=name == "global_assignment")
                elif name == "oracle":
                    groups = torch.where(scene.source.sum(-1) > 0., scene.source.argmax(-1), -1)
                    factors = MemoryFactors(scene.right, scene.left, groups)
                else:
                    factors = models[name].discover(*scene[:4], uniform=name == "membership")
                routing_ms = (time.perf_counter() - start) * 1000. + (score_ms if name in ("edge", "global_assignment") else 0.)
                rows[name].append(dict(**measure(factors, scene, gate), discovery_ms=routing_ms))
        reports[case] = {name: {key: statistics.mean(row[key] for row in sample_rows if key in row)
                                for key in sorted(set().union(*sample_rows))}
                         for name, sample_rows in rows.items()}
    return reports, hash_data.hexdigest()


def run(seed, steps, samples, gate, old_router):
    edge = TransitionRouter().eval()
    with torch.no_grad():
        edge.log_ratio.fill_(old_router)
    specs = dict(membership=(False, True), directed_observational=(False, False), directed_interventions=(True, False))
    models, hashes = {}, set()
    for name, (intervention, uniform) in specs.items():
        models[name], signature = fit(seed, steps, intervention=intervention, uniform=uniform)
        hashes.add(signature)
    if len(hashes) != 1:
        raise ValueError("Unmatched training scenes")
    result, held_hash = evaluate(models, edge, seed, gate, samples)
    return dict(seed=seed, held_sha256=held_hash, train_sha256=hashes.pop(), reports=result,
                model_weights={name: {p: v.tolist() for p, v in model.state_dict().items()} for name, model in models.items()})


def summarize(rows):
    first = rows[0]["reports"]
    result = {scene: {model: {measure: statistics.mean(r["reports"][scene][model][measure] for r in rows)
                              for measure in metrics if all(measure in x["reports"][scene][model] for x in rows)}
                      for model, metrics in arm.items()} for scene, arm in first.items()}
    improvements = {}
    for scene in ("directed_24", "unseen_4", "unseen_5"):
        observations = [r["reports"][scene] for r in rows]
        error0 = [x["membership"]["intervention_mse"] for x in observations]
        improvements[scene] = {name: _paired_summary(error0, [x[name]["intervention_mse"] for x in observations], m_family=2)
                               for name in ("directed_observational", "directed_interventions")}
    return dict(means=result, intervention_error_reduction=improvements)


@torch.inference_mode()
def replay_structure(archive, gate):
    """Give frozen routers selected pieces of oracle structure to locate errors."""
    conditions = ((1, "ring_24", [24, 24], False), (3, "directed_24", [6, 7, 8], True),
                  (7, "unseen_5", [4, 5, 6, 7, 8], True))
    result = {}
    for record in archive["rows"]:
        seed = record["seed"]
        router = OwnershipRouter().eval()
        router.load_state_dict({k: torch.tensor(v) for k, v in record["model_weights"]["directed_interventions"].items()})
        by_case = {}
        for index, name, sizes, directed in conditions:
            rng = np.random.default_rng(np.random.SeedSequence([254761, seed, index]))
            probes = sample(rng, archive["scenes_per_case"], sizes, 24, directed=directed, audit=True)
            rows = {tag: [] for tag in ("predicted", "same_groups_uniform", "known_sources", "known_groups")}
            for data in zip(*probes, strict=True):
                scene = Probes(*data)
                x, z, fingerprints, _ = router.prepare(*scene[:4])
                truth = scene.source.sum(-1) > 0.
                predicted = router.discover(*scene[:4])
                rows["predicted"].append(measure(predicted, scene, gate))
                known_sources = router.infer_groups(fingerprints, truth)
                known_groups = torch.where(truth, scene.source.argmax(-1), -1)
                for key, groups in (("same_groups_uniform", predicted.groups), ("known_sources", known_sources),
                                    ("known_groups", known_groups)):
                    k = int(groups.max()) + 1
                    if k == 0:
                        factors = predicted
                    else:
                        assignment = F.one_hot(groups.clamp_min(0), k).float() * (groups >= 0).unsqueeze(-1)
                        right, left = router.estimate(x, z, assignment, uniform=key == "same_groups_uniform")
                        factors = MemoryFactors(right, left, groups)
                    rows[key].append(measure(factors, scene, gate))
            by_case[name] = {arm: {field: statistics.mean(r[field] for r in entries)
                                  for field in ("partition_exact", "count_exact", "cubic_revision", "cubic_protected", "intervention_mse")}
                             for arm, entries in rows.items()}
            expected = record["reports"][name]["directed_interventions"]
            for field, value in by_case[name]["predicted"].items():
                if abs(value - expected[field]) > 1e-7:
                    raise ValueError(f"Frozen inference changed for seed {seed}, {name}, {field}")
        result[seed] = by_case
    means = {}
    for _, name, _, _ in conditions:
        rows = [case[name] for case in result.values()]
        means[name] = {arm: {field: statistics.mean(x[arm][field] for x in rows) for field in fields}
                       for arm, fields in rows[0].items()}
    return dict(seeds=archive["seeds"], means=means, per_seed=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-row", type=Path, required=True)
    parser.add_argument("--edge-row", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=list(range(1201, 1207)))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--samples", type=int, default=72)
    args = parser.parse_args()
    if min(args.steps, args.samples) < 1 or args.output.exists() or len(set(args.seed)) != len(args.seed):
        parser.error("Provide a fresh output, unique seeds and positive settings")
    torch.set_num_threads(1)
    gate_data = args.gate_row.read_bytes()
    gate = torch.tensor(json.loads(gate_data)["metrics"]["weights"])
    if args.replay:
        prior = args.replay.read_bytes()
        archive = json.loads(prior)
        if hashlib.sha256(gate_data).hexdigest() != archive["gate_sha256"]:
            parser.error("Replay must use the original grounding weights")
        _save_json(args.output, dict(input_sha256=hashlib.sha256(prior).hexdigest(), metrics=replay_structure(archive, gate)))
        raise SystemExit(0)
    if args.edge_row is None:
        parser.error("The comparison requires frozen edge-routing weights")
    edge_data = args.edge_row.read_bytes()
    ratio = json.loads(edge_data)["metrics"]["learned_log_ratio"]
    seeds = []
    for seed in args.seed:
        seeds.append(run(seed, args.steps, args.samples, gate, ratio))
        print(f"Completed P4-A seed {seed}", flush=True)
    sources = (Path(__file__), ROOT / "src/sakshi/block_ptd/memory_ownership.py")
    _save_json(args.output, dict(seeds=args.seed, steps=args.steps, scenes_per_case=args.samples, torch=torch.__version__,
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                 source_sha256={x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                                 gate_sha256=hashlib.sha256(gate_data).hexdigest(), edge_sha256=hashlib.sha256(edge_data).hexdigest(),
                                 metrics=summarize(seeds), rows=seeds))
