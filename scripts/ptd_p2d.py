"""Paired CPU experiments on addressed memory interference and consolidation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as stats
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from sakshi.block_ptd.consolidation_memory import ARMS, ConsolidationMemory
from sakshi.block_ptd.interference_tasks import OBSERVE, TASK_LEVELS, sample_interference
from sakshi.block_ptd.tasks import _holm_adjust, _paired_summary


def audit():
    generator = np.random.default_rng(28387)
    max_error = {}
    labels = 0
    for task, levels in TASK_LEVELS.items():
        for level in levels:
            sample = sample_interference(generator, 24, task, level, audit=True)
            labels += int((sample.answer >= 0).sum())
            if task == "conflict":
                for field in (sample.event, sample.address, sample.value):
                    assert torch.equal(field[::2], field[1::2])
                assert torch.equal(sample.answer[::2] != sample.answer[1::2], sample.revised[::2])

    sample = sample_interference(generator, 4, "partial", 3, audit=True)
    budgets = {}
    for arm in ARMS:
        torch.manual_seed(112)
        model = ConsolidationMemory(arm).double().eval()
        event, address, value, clock = sample[:4]
        args = event, address.double(), value.double(), clock.double()
        _, control, routing, elapsed, writable = model.memory_inputs(*args)
        logits, observed = model(*args, return_state=True)
        histories = []
        for a, b in model.affine(control, elapsed):
            state = torch.zeros_like(b[:, 0])
            trace = []
            for t in range(b.shape[1]):
                state = a[:, t] @ state + b[:, t]
                trace.append(state.flatten(-2))
            histories.append(torch.stack(trace, dim=1))
        expected = torch.cat(histories, dim=-1)
        torch.testing.assert_close(observed[..., :expected.size(-1)], expected, rtol=1e-12, atol=1e-12)
        max_error[arm] = float((observed[..., :expected.size(-1)] - expected).abs().max().detach())
        if arm in ("binary", "adaptive"):
            commit = torch.zeros_like(observed[:, 0, :, -1])
            trace = []
            for t in range(observed.size(1)):
                signed = expected[:, t, :, 0] - .5 * control[:, t, -2, None].tanh()
                auxiliary = control[:, t, -1, None]
                if arm == "adaptive":
                    radius = .04 + .45 * auxiliary.sigmoid()
                    high, low = signed >= radius, signed < -radius
                else:
                    accept = (expected[:, t, :, 1] + .5 * auxiliary.tanh()) >= 0.
                    high, low = accept & (signed >= 0.), accept & (signed < 0.)
                commit = torch.where(writable[:, t] & high, 1., torch.where(writable[:, t] & low, -1., commit))
                trace.append(commit)
            assert torch.equal(observed[..., -1], torch.stack(trace, dim=1))
        model.train()
        deployed, deployed_state = model(*args, return_state=True)
        torch.testing.assert_close(deployed, logits, rtol=0., atol=0.)
        assert torch.equal(deployed_state, observed)
        keep = sample.answer >= 0
        F.cross_entropy(deployed[keep], sample.answer[keep]).backward()
        active = [p for p in model.parameters()
                  if p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero() > 0]
        active_total = sum(p.numel() for p in active)
        assert active_total == sum(p.numel() for p in model.parameters()), (arm, active)
        assert torch.equal(routing.sum(dim=-1) > 0, sample.address.sum(dim=-1) > 0)
        assert not (writable & (event != OBSERVE).unsqueeze(-1)).any()
        budgets[arm] = (ConsolidationMemory(arm).state_bytes, active_total)
    assert len(set(budgets.values())) == 1
    return dict(symbolic_queries=labels, max_parallel_serial_evidence_error_fp64=max_error, budgets=budgets)


def fingerprint(digest, sample):
    for value in sample:
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())


@torch.inference_mode()
def evaluate(model, sample, task):
    accurate = []
    for start in range(0, len(sample.event), 8):
        result = model(*(x[start:start + 8] for x in sample[:4])).argmax(-1)
        accurate.append(result == sample.answer[start:start + 8])
    correct = torch.cat(accurate)
    result = {}
    for key, mask in (("all", sample.answer >= 0), ("target", sample.revised), ("protected", sample.protected)):
        n, successes = int(mask.sum()), int(correct[mask].sum())
        if n:
            result[key] = dict(n=n, correct=successes, accuracy=successes / n)
    if task == "conflict":
        paired = ((correct[::2] & correct[1::2]) | ~sample.revised[::2]).all(dim=1)
        result["both_clock_twins_correct"] = float(paired.float().mean())
    return result


def train(args):
    torch.manual_seed(args.seed)
    model = ConsolidationMemory(args.arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(np.random.SeedSequence([345671, args.seed]))
    train_hash, eval_hash = hashlib.sha256(), hashlib.sha256()
    start = time.perf_counter()
    training_queries = 0
    for step in range(args.steps):
        sample = sample_interference(rng, args.batch)
        fingerprint(train_hash, sample)
        keep = sample.answer >= 0
        training_queries += int(keep.sum())
        fraction = step / max(args.steps - 1, 1)
        optimizer.param_groups[0]["lr"] = args.lr * (.6 + .4 * math.cos(math.pi * fraction))
        logits = model(*sample[:4])
        loss = F.cross_entropy(logits[keep], sample.answer[keep], reduction="none")
        weights = 1. + sample.revised[keep]
        loss = (loss * weights).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    wall = time.perf_counter() - start

    model.eval()
    results = {}
    for i, (task, levels) in enumerate(TASK_LEVELS.items()):
        results[task] = {}
        for level in levels:
            held = np.random.default_rng(np.random.SeedSequence([16572, args.seed, i, level]))
            sample = sample_interference(held, args.eval_size, task, level, audit=True)
            fingerprint(eval_hash, sample)
            results[task][str(level)] = evaluate(model, sample, task)
    if args.checkpoint:
        args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
        torch.save(model.state_dict(), args.checkpoint)
    return dict(arm=args.arm, seed=args.seed, steps=args.steps, batch=args.batch, lr=args.lr, eval_size=args.eval_size,
                train_queries=training_queries, state_bytes=model.state_bytes,
                trainable_params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                training_sha256=train_hash.hexdigest(), held_sha256=eval_hash.hexdigest(),
                training_wall_s=wall, final_loss=float(loss.detach()), tests=results)


def _macro(run):
    return stats.mean(stats.mean(row["all"]["accuracy"] for row in tests.values()) for tests in run["tests"].values())


def summarize(folder, seeds):
    cases, commits = {}, set()
    for path in folder.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        row = record["metrics"]
        key = row["seed"], row["arm"]
        if key in cases:
            raise ValueError(f"Duplicate row {key}")
        cases[key] = row
        commits.add(record["source_commit"])
    if len(commits) != 1 or set(cases) != {(seed, arm) for seed in seeds for arm in ARMS}:
        raise ValueError("Incomplete comparison or inconsistent source snapshot")
    for seed in seeds:
        for field in ("state_bytes", "trainable_params", "training_sha256", "held_sha256", "train_queries",
                      "steps", "batch", "lr", "eval_size"):
            if len({cases[seed, arm][field] for arm in ARMS}) != 1:
                raise ValueError(f"Unmatched {field} for seed {seed}")

    scores, task_levels = {}, {}
    for arm in ARMS:
        rows = [cases[seed, arm] for seed in seeds]
        scores[arm] = [_macro(row) for row in rows]
        task_levels[arm] = {}
        for task, levels in TASK_LEVELS.items():
            task_levels[arm][task] = {}
            for level in levels:
                trials = [row["tests"][task][str(level)] for row in rows]
                metrics = {field: stats.mean(trial[field]["accuracy"] for trial in trials if field in trial)
                           for field in ("all", "target", "protected") if any(field in trial for trial in trials)}
                if task == "conflict":
                    metrics["both_twins"] = stats.mean(trial["both_clock_twins_correct"] for trial in trials)
                task_levels[arm][task][str(level)] = metrics

    comparators = ("evidence", "two_continuous", "retention_gate", "deltaproduct")
    contrasts = {f"{arm}_vs_{base}": _paired_summary(scores[arm], scores[base], m_family=8)
                 for arm in ("binary", "adaptive") for base in comparators}
    for key, p in _holm_adjust({k: row["p_sign_flip"] for k, row in contrasts.items()}).items():
        contrasts[key]["holm_sign_flip_p"] = p
    return dict(seeds=seeds, per_seed_macro=scores, task_levels=task_levels, contrasts=contrasts,
                state_bytes=cases[seeds[0], "evidence"]["state_bytes"],
                trainable_params=cases[seeds[0], "evidence"]["trainable_params"])


def factor_conflict(checkpoints, seeds, count):
    """Evaluate frozen models on jointly matched cadence and rumor-count interventions."""
    per_seed = {}
    for seed in seeds:
        trials = {(load, cadence): sample_interference(
            np.random.default_rng(np.random.SeedSequence([415092, seed])), count, "conflict", load,
            audit=True, cadence=cadence) for load in (0, 2, 9) for cadence in (2, 4, 8)}
        per_seed[seed] = {}
        for arm in ARMS:
            model = ConsolidationMemory(arm).eval()
            model.load_state_dict(torch.load(checkpoints / f"{seed}_{arm}.pt", map_location="cpu", weights_only=True))
            per_seed[seed][arm] = {f"{load}_{cadence}": evaluate(model, sample, "conflict")
                                   for (load, cadence), sample in trials.items()}
    averages = {}
    for arm in ARMS:
        averages[arm] = {}
        for load, cadence in trials:
            condition = f"{load}_{cadence}"
            rows = [per_seed[seed][arm][condition] for seed in seeds]
            averages[arm][condition] = dict(
                revision=stats.mean(row["target"]["accuracy"] for row in rows),
                both_twins=stats.mean(row["both_clock_twins_correct"] for row in rows))
    return dict(seeds=seeds, per_seed=per_seed, averages=averages)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "train", "summarize", "factor-conflict"))
    parser.add_argument("--arm", choices=ARMS, default="evidence")
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=.008)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.output.exists() or (args.checkpoint and args.checkpoint.exists()):
        parser.error("Choose new output paths")
    if min(args.seed, args.steps, args.batch, args.eval_size) < 1 or args.eval_size % 2 or args.lr <= 0.:
        parser.error("Use positive settings and an even held-out sample size")
    if args.command == "summarize" and (args.rows is None or not args.seeds or len(set(args.seeds)) < 3):
        parser.error("Pass the rows directory and at least three distinct seeds")
    if args.command == "factor-conflict" and (args.checkpoint_dir is None or not args.seeds):
        parser.error("Pass the checkpoint directory and seed IDs")
    torch.set_num_threads(1)
    runner = {"audit": audit, "train": lambda: train(args), "summarize": lambda: summarize(args.rows, args.seeds),
              "factor-conflict": lambda: factor_conflict(args.checkpoint_dir, args.seeds, args.eval_size)}
    record = dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  slurm_job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, numpy=np.__version__,
                  metrics=runner[args.command]())
    _save_json(args.output, record)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
