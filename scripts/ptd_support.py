"""Compact paired CPU evaluation of branching, merging and proof retraction."""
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

from ptd_p19_suite import ROOT, _save_json
from sakshi.block_ptd.collective_phase import ARMS
from sakshi.block_ptd.support_reasoner import SupportReasoner
from sakshi.block_ptd.support_tasks import sample_support


MODES = ("merge", "retract")
LEVELS = (4, 8, 16)


def inputs(graph):
    return graph.parents, graph.edge, graph.prior, graph.update


def update_hash(digest, graph):
    for tensor in graph:
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())


@torch.inference_mode()
def evaluate(model, graph, depth, *, extra=False):
    pre, post = model.support_forward(*inputs(graph), depth, extra=extra)
    correct = ((post >= 0) == graph.target).all(-1)
    changed = (graph.prior != graph.target).any(-1)
    nonroot = graph.depth > 0
    masks = dict(all=nonroot, revision=changed & nonroot,
                 redundant=nonroot & graph.downstream & ~changed,
                 unrelated=nonroot & ~graph.downstream,
                 conflict_resolution=nonroot & graph.prior.all(-1) & ~graph.target.all(-1))
    scores = {key: float(correct[mask].float().mean()) for key, mask in masks.items() if mask.any()}
    scores["prior"] = float(((pre >= 0) == graph.prior).all(-1)[nonroot].float().mean())
    return scores


def fit(arm, seed, steps):
    torch.manual_seed(seed)
    model = SupportReasoner(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=1e-4)
    rng = np.random.default_rng(np.random.SeedSequence([99315, seed]))
    train_hash, held_hash = hashlib.sha256(), hashlib.sha256()
    work = 0
    start = time.perf_counter()
    for step in range(steps):
        depth = int(rng.integers(2, 6))
        graph = sample_support(rng, 12, depth, MODES[step % len(MODES)])
        update_hash(train_hash, graph)
        work += graph.depth.numel() * (6 * depth + 12)
        pre, post = model.support_forward(*inputs(graph), depth)
        active = graph.depth > 0
        weights = 1. + (graph.prior[active] != graph.target[active]).any(-1, keepdim=True)
        loss = (F.binary_cross_entropy_with_logits(post[active], graph.target[active].float(), reduction="none")
                * weights).sum() / (2 * weights.sum())
        loss = loss + .25 * F.binary_cross_entropy_with_logits(pre[active], graph.prior[active].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    wall = time.perf_counter() - start
    model.eval()
    results = {}
    for i, mode in enumerate(MODES):
        results[mode] = {}
        for depth in LEVELS:
            generator = np.random.default_rng(np.random.SeedSequence([57713, seed, i, depth]))
            graph = sample_support(generator, 48, depth, mode, audit=True)
            update_hash(held_hash, graph)
            row = evaluate(model, graph, depth)
            if arm in ("collective", "monostable", "retention") and depth == LEVELS[-1]:
                row["extended"] = evaluate(model, graph, depth, extra=True)
            results[mode][depth] = row
    return dict(arm=arm, seed=seed, steps=steps, train_sha256=train_hash.hexdigest(), held_sha256=held_hash.hexdigest(),
                node_rounds=work, params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                state_bytes=model.carried_bytes_per_node, train_s=wall, results=results)


def summarize(folder):
    rows, commits = {}, set()
    for file in folder.glob("*.json"):
        record = json.loads(file.read_text(encoding="utf-8"))
        row = record["metrics"]
        key = row["seed"], row["arm"]
        if key in rows:
            raise ValueError(f"Duplicate row {key}")
        rows[key] = row
        commits.add(record["source_commit"])
    seeds = sorted({seed for seed, _ in rows})
    if len(seeds) != 3 or set(rows) != {(s, a) for s in seeds for a in ARMS} or len(commits) != 1:
        raise ValueError("Expected three complete paired seeds from one snapshot")
    for seed in seeds:
        for field in ("params", "state_bytes", "steps", "train_sha256", "held_sha256", "node_rounds"):
            if len({rows[seed, arm][field] for arm in ARMS}) != 1:
                raise ValueError(f"Unpaired {field} at seed {seed}")
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for mode in MODES:
            result[arm][mode] = {}
            for depth in LEVELS:
                sample = [rows[s, arm]["results"][mode][str(depth)] for s in seeds]
                merged = {k: statistics.mean(row[k] for row in sample if k in row)
                          for k in set().union(*sample) if k != "extended"}
                if "extended" in sample[0]:
                    merged["extended"] = {k: statistics.mean(row["extended"][k] for row in sample if k in row["extended"])
                                          for k in set().union(*(row["extended"] for row in sample))}
                result[arm][mode][depth] = merged
    return dict(seeds=seeds, means=result, params=rows[seeds[0], "collective"]["params"],
                state_bytes=rows[seeds[0], "collective"]["state_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "summarize"))
    parser.add_argument("--arm", choices=ARMS, default="collective")
    parser.add_argument("--seed", type=int, default=901)
    parser.add_argument("--steps", type=int, default=280)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists() or (args.command == "summarize" and args.rows is None):
        parser.error("Provide valid settings and a fresh output")
    torch.set_num_threads(1)
    metrics = fit(args.arm, args.seed, args.steps) if args.command == "train" else summarize(args.rows)
    _save_json(args.output, dict(metrics=metrics, slurm_job=os.environ.get("SLURM_JOB_ID"),
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
    print(args.output, flush=True)
