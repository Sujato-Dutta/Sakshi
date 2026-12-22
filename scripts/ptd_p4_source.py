"""P4-C paired source audit with the P4-B graph and revision pipeline frozen."""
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

from ptd_p19_suite import ROOT, _save_json
from ptd_p4_ownership import Probes, measure, sample
from ptd_p4_response import CASES, factors_from_groups, retention_sources, tree_groups
from sakshi.block_ptd.memory_ownership import OwnershipRouter
from sakshi.block_ptd.source_audit import audit_sources
from sakshi.block_ptd.tasks import _paired_summary


SEEDS = tuple(range(1401, 1407))
DIRECTED = ("self_response", "outgoing", "peeling", "oracle_sources")
NOISE_GOOD, NOISE_POOR = .08, .29


def source_groups(router, scene, fingerprint):
    strength, threshold = retention_sources(*scene[:4])
    return router.infer_groups(fingerprint, torch.from_numpy(strength >= threshold))


def audited_groups(scene, groups):
    """Return the two audited masks and computational diagnostics from the same regressions."""
    noise = np.where(scene.quality.numpy() > .5, NOISE_GOOD, NOISE_POOR)
    x, y = (arg.T.numpy() for arg in (scene.stimulus, scene.immediate))
    variants = {arm: groups.clone() for arm in ("outgoing", "peeling")}
    record = dict(groups=0, rank_abstentions=0, outgoing_empty=0, peeling_empty=0, max_size=0,
                  min_rank_fraction=1., max_condition=0., max_passes=0)
    timing = dict(outgoing=0., peeling=0.)
    for component in groups[groups >= 0].unique().tolist():
        members = (groups == component).nonzero(as_tuple=True)[0]
        start = time.perf_counter()
        indices = members.numpy()
        audit = audit_sources(x[indices], y[indices], noise)
        elapsed = (time.perf_counter() - start) * 1000.
        record["groups"] += 1
        record["rank_abstentions"] += audit.status != "ok"
        record["outgoing_empty"] += audit.outgoing_empty
        record["peeling_empty"] += audit.recurrent_empty
        record["max_size"] = max(record["max_size"], len(members))
        record["min_rank_fraction"] = min(record["min_rank_fraction"], audit.rank / len(members))
        record["max_condition"] = max(record["max_condition"], audit.condition or 0.)
        record["max_passes"] = max(record["max_passes"], audit.passes)
        for arm, keep in (("outgoing", audit.outgoing), ("peeling", audit.recurrent)):
            start = time.perf_counter()
            variants[arm][members[~torch.from_numpy(keep)]] = -1
            # Both timings include the shared full audit, a conservative upper bound for the one-pass arm.
            timing[arm] += elapsed + (time.perf_counter() - start) * 1000.
    return variants, record, timing


def metrics(factors, scene, gate):
    true_sources = scene.source.sum(-1) > 0.
    assumed = factors.groups >= 0
    values = measure(factors, scene, gate)
    values.update(source_hits=int((true_sources & assumed).sum()), source_total=int(true_sources.sum()),
                  descendant_admissions=int((~true_sources & assumed).sum()), descendant_total=int((~true_sources).sum()))
    return values


def average(rows):
    counts = ("source_hits", "source_total", "descendant_admissions", "descendant_total")
    common_metrics = set.intersection(*(set(r) for r in rows)) - set(counts)
    totals = {k: sum(r[k] for r in rows) for k in counts}
    report = {k: statistics.mean(r[k] for r in rows) for k in sorted(common_metrics)}
    report.update(totals, source_recall=totals["source_hits"] / totals["source_total"])
    if totals["descendant_total"]:
        report["descendant_false_admission"] = totals["descendant_admissions"] / totals["descendant_total"]
    return report


@torch.inference_mode()
def comparison(archive, gate, samples):
    reports = []
    for seed, pretrained in zip(SEEDS, archive["rows"], strict=True):
        router = OwnershipRouter().eval()
        router.load_state_dict({k: torch.tensor(v) for k, v in pretrained["model_weights"]["directed_interventions"].items()})
        rows, diagnostic = {}, {}
        digest = hashlib.sha256()
        for index, (case, (sizes, observations, directed)) in enumerate(CASES.items()):
            assert observations == 24
            rng = np.random.default_rng(np.random.SeedSequence([339157, seed, index]))
            examples = sample(rng, samples, sizes, observations, directed=directed, audit=True)
            for tensor in examples:
                digest.update(tensor.numpy().tobytes())
            records = {key: [] for key in (DIRECTED if directed else ("tree_reassign_frozen",))}
            numerical = []
            for data in zip(*examples, strict=True):
                scene = Probes(*data)
                start = time.perf_counter()
                x, z, fingerprints, _ = router.prepare(*scene[:4])
                base = source_groups(router, scene, fingerprints) if directed else tree_groups(
                    x, z, torch.ones_like(scene.prior, dtype=torch.bool), refine=True)
                common_ms = (time.perf_counter() - start) * 1000.
                if directed:
                    changed, rank, timing = audited_groups(scene, base)
                    numerical.append(rank)
                    start = time.perf_counter()
                    oracle = router.infer_groups(fingerprints, scene.source.sum(-1) > 0.)
                    oracle_ms = (time.perf_counter() - start) * 1000.
                    variants = dict(self_response=base, **changed, oracle_sources=oracle)
                    timing.update(self_response=0., oracle_sources=oracle_ms)
                else:
                    variants = dict(tree_reassign_frozen=base)
                    timing = dict(tree_reassign_frozen=0.)
                for arm, groups in variants.items():
                    start = time.perf_counter()
                    f = factors_from_groups(router, x, z, groups, uniform=not directed)
                    detection_ms = common_ms + timing[arm] + (time.perf_counter() - start) * 1000.
                    records[arm].append(dict(**metrics(f, scene, gate), discovery_ms=detection_ms,
                                             audit_ms=timing[arm]))
            rows[case] = {arm: average(entries) for arm, entries in records.items()}
            if numerical:
                diagnostic[case] = dict(groups=sum(x["groups"] for x in numerical),
                                        rank_abstentions=sum(x["rank_abstentions"] for x in numerical),
                                        outgoing_empty=sum(x["outgoing_empty"] for x in numerical),
                                        peeling_empty=sum(x["peeling_empty"] for x in numerical),
                                        max_size=max(x["max_size"] for x in numerical),
                                        min_rank_fraction=min(x["min_rank_fraction"] for x in numerical),
                                        max_condition=max(x["max_condition"] for x in numerical),
                                        max_passes=max(x["max_passes"] for x in numerical))
        reports.append(dict(seed=seed, p4a_seed=pretrained["seed"], held_sha256=digest.hexdigest(),
                            metrics=rows, regression=diagnostic))
        print(f"Completed P4-C seed {seed}", flush=True)
    return reports


def summarize(rows):
    means = {case: {arm: {k: statistics.mean(row["metrics"][case][arm][k] for row in rows) for k in measures
                          if all(k in row["metrics"][case][arm] for row in rows)}
                    for arm, measures in group.items()} for case, group in rows[0]["metrics"].items()}
    values = [{arm: p["partition_exact"] for arm, p in row["metrics"]["directed_24"].items()} for row in rows]
    impacts = {arm: _paired_summary([r[arm] for r in values], [r["self_response"] for r in values], m_family=2)
               for arm in ("outgoing", "peeling")}
    gates = {}
    primary = means["directed_24"]["peeling"]
    for label, metric, threshold in (("partition", "partition_exact", .90), ("revision", "cubic_revision", .99),
                                     ("protected", "cubic_protected", .99), ("intervention_mse", "intervention_mse", .003)):
        actual = primary[metric]
        gates[label] = dict(actual=actual, threshold=threshold,
                            passed=actual <= threshold if label == "intervention_mse" else actual >= threshold)
    return dict(means=means, primary="directed_24/peeling", partition_contrasts=impacts, directed_gates=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p4a", type=Path, required=True)
    parser.add_argument("--gate-row", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=72)
    args = parser.parse_args()
    if args.samples < 1 or args.output.exists():
        parser.error("Use positive sample counts and a fresh output")
    torch.set_num_threads(1)
    raw, weights = (path.read_bytes() for path in (args.p4a, args.gate_row))
    archive = json.loads(raw)
    gate_sha = hashlib.sha256(weights).hexdigest()
    if archive["gate_sha256"] != gate_sha:
        parser.error("P4-C requires the original frozen grounding weights")
    rows = comparison(archive, torch.tensor(json.loads(weights)["metrics"]["weights"]), args.samples)
    sources = (Path(__file__), ROOT / "src/sakshi/block_ptd/source_audit.py", Path(__file__).with_name("ptd_p4_response.py"),
               Path(__file__).with_name("ptd_p4_ownership.py"))
    _save_json(args.output, dict(seeds=SEEDS, observations_per_scene=24, samples=args.samples,
                                 p4a_sha256=hashlib.sha256(raw).hexdigest(), gate_sha256=gate_sha, rows=rows,
                                 noise_scales=dict(high_quality=NOISE_GOOD, low_quality=NOISE_POOR),
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                 source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                                 torch=torch.__version__, python=platform.python_version(), cpu=platform.platform(),
                                 **summarize(rows)))
