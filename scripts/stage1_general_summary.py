"""Collect the final paired Stage 1 results after both Slurm arrays finish."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import subprocess

from stage1_general_gates import SEEDS, decision
from stage1_general_lock import ARMS, digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def charged_device_hours(ids):
    output = subprocess.check_output(["sacct", "-j", ",".join(map(str, ids)), "-X", "-n", "-P",
                                      "--format=JobID,State,ElapsedRaw,AllocNodes"], text=True)
    details = []
    for line in output.splitlines():
        job_id, state, elapsed, nodes = line.split("|")
        if not job_id or not nodes:
            continue
        details.append({"job_id": job_id, "state": state, "elapsed_seconds": int(elapsed), "nodes": int(nodes)})
    seconds = sum(3 * row["nodes"] * row["elapsed_seconds"] for row in details)
    return seconds / 3600, details


def summarize(root, a100_hours, allocations):
    scores = {arm: {} for arm in ARMS}
    curves = {arm: {} for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    fixtures_pass = True
    violation_count = 0
    for seed in SEEDS:
        peer = root / "qualification" / f"seed-{seed}"
        for line in (peer / "qualification.sha256").read_text(encoding="utf-8").splitlines():
            expected, filename = line.split(maxsplit=1)
            if digest(peer / filename) != expected:
                raise ValueError(f"Qualification checksum mismatch for {seed}/{filename}")
        for arm in ARMS:
            path = peer / arm
            result = read(path / "qualification.json")
            if not result["complete"] or result["official_test_accessed"]:
                raise ValueError(f"Incomplete or unsealed result for {seed}/{arm}")
            source = read(path / "scores_20.json")
            curve = [row["accuracy"] for row in read(path / "clutrr.json")["trained"]["curve"]]
            scores[arm][seed] = {**{name: source[name]["score"] for name in ("ada", "clrs", "minigrid")},
                                  "clutrr": curve[-1]}
            curves[arm][seed] = curve
            governance = read(path / "s12.json")
            counts[arm].update(governance["counts"])
            fixtures_pass &= governance["fixtures_pass"]
            violation_count += governance["counts"]["violations"]
            violation_count += sum(episode["violations"] for episode in source["ada"]["episodes"])
    full = counts["full"]
    ratios = {"certifiable_execution": full["valid"] / max(1, full["certifiable"]),
              "historical_retention": full["history_hits"] / max(1, full["history_total"]),
              "unaffected_retention": full["unaffected_hits"] / max(1, full["unaffected_total"]),
              "violations": violation_count, "fixtures_pass": fixtures_pass}
    result = decision(scores, curves, ratios, a100_hours)
    result.update({"scores": scores, "transfer_curves": curves, "governance": ratios,
                   "governance_counts": counts, "allocated_a100_hours": a100_hours,
                   "slurm_allocations": allocations, "official_test_accessed": False})
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gpu-jobs", type=int, nargs="+", required=True)
    args = parser.parse_args()
    a100_hours, jobs = charged_device_hours(args.gpu_jobs)
    result = summarize(args.root, a100_hours, jobs)
    output = args.root / "qualification_summary.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
