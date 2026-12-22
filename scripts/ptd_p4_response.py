"""P4-B paired response discovery with separated discovery and restoration timings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from ptd_p3_routing import TransitionRouter
from ptd_p4_ownership import Probes, edge_factors, measure, sample
from sakshi.block_ptd.memory_ownership import MemoryFactors, OwnershipRouter
from sakshi.block_ptd.null_phase import cubic_flow
from sakshi.block_ptd.response_discovery import (deletion_deltas, insertion_coefficient, insertion_delta,
                                               refine_partition, response_tree, self_response)


CASES = {
    "ring_24": ([24, 24], 24, False),
    "directed_24": ([6, 7, 8], 24, True),
    "unseen_ring_1": ([24], 24, False),
    "unseen_ring_4": ([24] * 4, 24, False),
    "unseen_ring_5": ([24] * 5, 24, False),
    "unseen_directed_1": ([9], 24, True),
    "unseen_directed_4": ([5, 6, 7, 8], 24, True),
    "unseen_directed_5": ([4, 5, 6, 7, 8], 24, True),
}
SEEDS = tuple(range(1301, 1307))


def factors_from_groups(router, x, z, groups, *, uniform=False):
    count = int(groups.max()) + 1
    if count == 0:
        empty = x.new_zeros((x.size(-1), 0))
        return MemoryFactors(empty, empty, groups)
    source = F.one_hot(groups.clamp_min(0), count).to(x) * (groups >= 0).unsqueeze(-1)
    h, l = router.estimate(x, z, source, uniform=uniform)
    return MemoryFactors(h, l, groups)


def tree_groups(x, z, candidates, *, refine):
    groups = torch.full_like(candidates, -1, dtype=torch.long)
    if not candidates.any():
        return groups
    fit_x = x[:, candidates].T.numpy().astype(np.float64)
    fit_z = z[:, candidates].T.numpy().astype(np.float64)
    labels, _ = response_tree(fit_x, fit_z)
    if refine:
        labels, _ = refine_partition(fit_x, fit_z, labels)
    groups[candidates] = torch.from_numpy(labels)
    return groups


def retention_sources(stimulus, immediate, steady, quality):
    weight = (1. + 3. * quality).sqrt().unsqueeze(-1)
    strengths = self_response(*(v.mul(weight).double().numpy() for v in (stimulus, immediate, steady)))
    # For the registered lazy-source family, positive carry is separated from zero.
    # Estimate the high-carry regime from the upper half of observed coordinates.
    threshold = .50 * float(np.median(np.sort(strengths)[len(strengths) // 2:]))
    threshold = float(np.clip(threshold, .15, .55))
    return strengths, threshold


def edited_sources(router, scene, *, adjust=True):
    """Select deletions and insertions on held-out probes, then refit all factors."""
    split = torch.arange(len(scene.quality)) % 3 == 2
    training = tuple(field[~split] for field in scene[:4])
    held = tuple(field[split] for field in scene[:4])
    x, z, fingerprints, _ = router.prepare(*training)
    held_x, held_z, _, _ = router.prepare(*held)
    strengths, threshold = retention_sources(*training)
    groups = router.infer_groups(fingerprints, torch.from_numpy(strengths >= threshold))
    if not adjust or not (groups >= 0).any():
        return groups, (0, 0)

    # Normalize the two splits separately, both before fitting and when scoring.
    a, b = x.double().numpy(), z.double().numpy()
    hx, hz = held_x.double().numpy(), held_z.double().numpy()

    def estimate(assignment):
        f = factors_from_groups(router, x, z, assignment)
        return f.right.double().numpy(), f.left.double().numpy()

    h, l = estimate(groups)
    delta = deletion_deltas(hx, hz, h, l, groups.numpy())
    removed = 0
    for i in np.argsort(strengths):
        g = int(groups[i])
        if g < 0 or (groups == g).sum() < 2 or strengths[i] >= threshold + .12 or not np.isfinite(delta[:, i]).all():
            continue
        # Zero extraction and nonpositive held-out response gain can remove a marginal source.
        if delta[:, i].mean() <= 0.:
            groups[i] = -1
            removed += 1
            h, l = estimate(groups)
            delta = deletion_deltas(hx, hz, h, l, groups.numpy())

    added = 0
    for i in np.argsort(-strengths):
        if groups[i] >= 0 or strengths[i] < max(0., threshold - .15):
            continue
        prototypes = torch.stack([fingerprints[groups == g].mean(0) for g in range(h.shape[1])])
        similarities = router.membership_logits(fingerprints[i], F.normalize(prototypes, dim=-1))
        score, best = similarities.max(dim=0)
        if score < 0.:
            continue
        mode = int(best)
        rate = insertion_coefficient(a, b, h, l, i, mode)
        effect = insertion_delta(hx, hz, h, l, i, mode, rate)
        if rate <= 0. or effect.mean() >= -1e-9:
            continue
        groups[i] = mode
        added += 1
        h, l = estimate(groups)
    return groups, (removed, added)


@torch.inference_mode()
def comparison(archive, ratio, gate, samples):
    edge = TransitionRouter().eval()
    edge.log_ratio.fill_(ratio)
    result = []
    for seed, frozen in zip(SEEDS, archive["rows"], strict=True):
        router = OwnershipRouter().eval()
        router.load_state_dict({k: torch.tensor(v) for k, v in frozen["model_weights"]["directed_interventions"].items()})
        rows, digest = {}, hashlib.sha256()
        for i, (case, (sizes, count, directed)) in enumerate(CASES.items()):
            rng = np.random.default_rng(np.random.SeedSequence([785233, seed, i]))
            batch = sample(rng, samples, sizes, count, directed=directed, audit=True)
            for value in batch:
                digest.update(value.numpy().tobytes())
            names = ("factorized", "global_assignment", "tree", "tree_reassign")
            if directed:
                names += ("self_response", "split_self_response", "source_edits")
            scores = {name: [] for name in names}
            for data in zip(*batch, strict=True):
                scene = Probes(*data)
                for name in names:
                    start = time.perf_counter()
                    edits = (0, 0)
                    if name == "factorized":
                        factors = router.discover(*scene[:4])
                    elif name == "global_assignment":
                        response = scene.immediate if directed else (scene.immediate - .65 * scene.stimulus) / .35
                        logit = edge.scores(scene.stimulus[None], response[None], scene.quality[None])[0]
                        factors = edge_factors(logit, global_assignment=True)
                    else:
                        x, z, fingerprint, logits = router.prepare(*scene[:4])
                        if name in ("tree", "tree_reassign"):
                            candidates = (logits >= 0.) if directed else torch.ones_like(logits, dtype=torch.bool)
                            groups = tree_groups(x, z, candidates, refine=name == "tree_reassign")
                        elif name == "self_response":
                            strength, threshold = retention_sources(*scene[:4])
                            groups = router.infer_groups(fingerprint, torch.from_numpy(strength >= threshold))
                        else:
                            groups, edits = edited_sources(router, scene, adjust=name == "source_edits")
                        factors = factors_from_groups(router, x, z, groups, uniform=not directed)
                    discovery_ms = (time.perf_counter() - start) * 1000.
                    start = time.perf_counter()
                    for _ in range(3):
                        factors.restore(scene.prior[:, None], lambda m: cubic_flow(m, .4, 1.2))
                    restored_ms = (time.perf_counter() - start) * (1000. / 3.)
                    scores[name].append(dict(**measure(factors, scene, gate), discovery_ms=discovery_ms,
                                             restore_ms=restored_ms, deletions=edits[0], insertions=edits[1]))
            rows[case] = {arm: {key: statistics.mean(r[key] for r in ar) for key in sorted(set.intersection(*(set(r) for r in ar)))}
                          for arm, ar in scores.items()}
        result.append(dict(seed=seed, p4a_seed=frozen["seed"], observations_sha256=digest.hexdigest(), scores=rows))
        print(f"Completed P4-B seed {seed}", flush=True)
    return result


def summarize(rows):
    counts = rows[0]["scores"]
    return {case: {name: {k: statistics.mean(row["scores"][case][name][k] for row in rows)
                          for k in metrics if all(k in row["scores"][case][name] for row in rows)}
                   for name, metrics in modes.items()} for case, modes in counts.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p4a", type=Path, required=True)
    parser.add_argument("--gate-row", type=Path, required=True)
    parser.add_argument("--edge-row", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=48)
    args = parser.parse_args()
    if args.samples < 1 or args.output.exists():
        parser.error("Use a positive sample count and a new output file")
    torch.set_num_threads(1)
    original, gate_raw, edge_raw = (p.read_bytes() for p in (args.p4a, args.gate_row, args.edge_row))
    archive = json.loads(original)
    gate_sha, edge_sha = hashlib.sha256(gate_raw).hexdigest(), hashlib.sha256(edge_raw).hexdigest()
    if archive["gate_sha256"] != gate_sha or archive["edge_sha256"] != edge_sha:
        parser.error("Use the same frozen grounding policy and edge router as P4-A")
    rows = comparison(archive, json.loads(edge_raw)["metrics"]["learned_log_ratio"],
                      torch.tensor(json.loads(gate_raw)["metrics"]["weights"]), args.samples)
    artifacts = (Path(__file__), ROOT / "src/sakshi/block_ptd/response_discovery.py", Path(__file__).with_name("ptd_p4_ownership.py"))
    _save_json(args.output, dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                 source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
                                 python=platform.python_version(), torch=torch.__version__, cpu=platform.platform(),
                                 p4a_sha256=hashlib.sha256(original).hexdigest(), gate_sha256=gate_sha, edge_sha256=edge_sha,
                                 scenes_per_condition=args.samples, seeds=SEEDS, means=summarize(rows), rows=rows))
