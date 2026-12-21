"""Matched CPU pilot for P2-C associative revision."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from p2_paired import contradictory_trials
from sakshi.block_ptd.associative_phase import AssociativePhase, MATRIX_ARMS, projective_flow
from sakshi.block_ptd.p19_baselines import DeltaProductLayer
from sakshi.block_ptd.revision_tasks import PAD, PRESSURE_SPLIT, SPLITS, VOCAB, sample_revision, symbolic_legacy
from sakshi.block_ptd.tasks import _holm_adjust, _paired_summary


ARMS = (*MATRIX_ARMS, "deltaproduct")
FOLLOWUP_ARMS = (*ARMS, "hysteresis_st", "adaptive_st")


class DeltaProductRevision(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, width)
        self.mixer = DeltaProductLayer(width, state_dim=6, conv_width=1)
        self.readout = nn.Linear(width, 2)

    def forward(self, tokens, dt, **_):
        return self.readout(self.mixer(self.embedding(tokens), dt_scale=dt, valid_mask=tokens != PAD))

    @property
    def carried_values(self):
        return self.mixer.carried_state_floats(1)


def make_model(arm):
    if arm != "deltaproduct":
        return AssociativePhase(arm.removesuffix("_st"), straight_through=arm.endswith("_st"))
    with torch.device("meta"):
        target = sum(p.numel() for p in AssociativePhase("adaptive").parameters())
        widths = range(8, 33)
        width = min(widths, key=lambda n: abs(sum(p.numel() for p in DeltaProductRevision(n).parameters()) - target))
    return DeltaProductRevision(width)


def audit():
    checks = 0
    for seed in range(301, 321):
        for duration in (.9, 2.5):
            for x, dt, query, y in contradictory_trials(seed, 96, duration).values():
                for tokens, clock, q, answer in zip(x.tolist(), dt.squeeze(-1).tolist(), query.tolist(),
                                                   y[:, 0].tolist(), strict=True):
                    if symbolic_legacy(tokens, clock, q) != answer:
                        raise AssertionError(f"Legacy label mismatch at seed {seed}, duration {duration}")
                    checks += 1
    torch.manual_seed(746)
    x = sample_revision(np.random.default_rng(746), 8, "clock_fine", audit=True)
    errors = {}
    for arm in ("hysteresis", "adaptive"):
        model = AssociativePhase(arm).double()
        if arm == "adaptive":
            with torch.no_grad():
                model.adaptive.weight.normal_(0., .2)
        hidden, a, b, _, writable = model.controls(x.tokens, x.delta.double())
        _, evidence, phase = model(x.tokens, x.delta.double(), hard=True, return_trace=True)
        lo, hi = model.thresholds(hidden)
        lo, hi = torch.broadcast_to(lo, phase.shape), torch.broadcast_to(hi, phase.shape)
        state, commit = torch.zeros_like(evidence[:, 0]), torch.zeros_like(phase[:, 0])
        serial_states, serial_commit = [], []
        for t in range(evidence.shape[1]):
            state = (a[:, t] @ state.unsqueeze(-1)).squeeze(-1) + b[:, t]
            score = model.score(state).squeeze(-1)
            high = (score >= hi[:, t]) & writable[:, t]
            low = (score < lo[:, t]) & writable[:, t]
            commit = torch.where(high, 1., torch.where(low, -1., commit))
            serial_states.append(state)
            serial_commit.append(commit)
        expected_e, expected_m = torch.stack(serial_states, 1), torch.stack(serial_commit, 1)
        torch.testing.assert_close(evidence, expected_e, atol=1e-12, rtol=1e-12)
        assert torch.equal(phase, expected_m)
        errors[arm] = float((evidence - expected_e).abs().max().detach())
    key = torch.randn(64, 5, dtype=torch.float64)
    drive = torch.randn_like(key)
    rate = torch.rand(64, 2, dtype=key.dtype)
    left, right = torch.rand(2, 64, 1, dtype=key.dtype).unbind(0)
    a_1, b_1 = projective_flow(key, rate, drive, left)
    a_2, b_2 = projective_flow(key, rate, drive, right)
    a, b = projective_flow(key, rate, drive, left + right)
    torch.testing.assert_close(a, a_2 @ a_1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(b, (a_2 @ b_1.unsqueeze(-1)).squeeze(-1) + b_2, atol=1e-12, rtol=1e-12)
    return dict(legacy_oracle_rows=checks, parallel_serial_fp64_max_error=errors)


def update_hash(digest, sample):
    for value in sample:
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())


@torch.inference_mode()
def evaluate(model, sample, split, *, hard):
    correct = []
    for start in range(0, len(sample.tokens), 8):
        logits = model(sample.tokens[start:start + 8], sample.delta[start:start + 8], hard=hard)
        correct.append(logits.argmax(-1) == sample.labels[start:start + 8])
    correct = torch.cat(correct)
    result = {}
    for name, mask in (("all", sample.labels >= 0), ("revision", sample.revision), ("retention", sample.retention)):
        n, accurate = int(mask.sum()), int(correct[mask].sum())
        result[name] = dict(n=n, correct=accurate, acc=accurate / n)
    if split.startswith("clock_"):
        pairs = ((correct[::2] & correct[1::2]) | ~sample.revision[::2]).all(dim=1)
        counts = dict(pairs=int(pairs.numel()), both_correct=int(pairs.sum()))
        for cadence, subset in (("reject", slice(None, None, 2)), ("revise", slice(1, None, 2))):
            counts[cadence] = float(correct[subset][sample.revision[subset]].float().mean())
        result["clock_pairs"] = counts
    return result


def train(args):
    torch.manual_seed(args.seed)
    model = make_model(args.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    curriculum = "train_pressure" if args.followup else "train"
    held_splits = (*SPLITS, PRESSURE_SPLIT) if args.followup else SPLITS
    rng = np.random.default_rng(np.random.SeedSequence([623451, args.seed]))
    train_hash, eval_hash = hashlib.sha256(), hashlib.sha256()
    start = time.perf_counter()
    for step in range(args.steps):
        sample = sample_revision(rng, args.batch, curriculum)
        update_hash(train_hash, sample)
        fraction = step / max(1, args.steps - 1)
        optimizer.param_groups[0]["lr"] = args.lr * (.6 + .4 * math.cos(math.pi * fraction))
        logits = model(sample.tokens, sample.delta, temperature=.36 - .24 * fraction)
        keep = sample.labels >= 0
        loss = F.cross_entropy(logits[keep], sample.labels[keep], reduction="none")
        weights = 1. + sample.revision[keep]
        loss = (loss * weights).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    elapsed = time.perf_counter() - start
    model.eval()
    results, soft = {}, {}
    for i, split in enumerate(held_splits):
        held_rng = np.random.default_rng(np.random.SeedSequence([24091, args.seed, i]))
        sample = sample_revision(held_rng, args.eval_size, split, audit=True)
        update_hash(eval_hash, sample)
        results[split] = evaluate(model, sample, split, hard=True)
        if args.model not in ("evidence", "deltaproduct"):
            soft[split] = evaluate(model, sample, split, hard=False)
    result = dict(seed=args.seed, model=args.model, updates=args.steps, batch=args.batch, lr=args.lr,
                  eval_size=args.eval_size, curriculum=curriculum, hard=results, soft=soft,
                  params=sum(p.numel() for p in model.parameters()),
                  connected_params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                  carried_values=model.carried_values, final_loss=float(loss.detach()), train_s=elapsed,
                  train_sha256=train_hash.hexdigest(), held_sha256=eval_hash.hexdigest())
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
    return result


def summarize(folder, followup):
    cohort = defaultdict(dict)
    commits = set()
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text())
        row = record["metrics"]
        seed, arm = row["seed"], row["model"]
        if arm in cohort[seed]:
            raise ValueError(f"Duplicate row for {seed}, {arm}")
        cohort[seed][arm] = row
        commits.add(record["source_commit"])
    if len(cohort) < 3 or len(commits) != 1:
        raise ValueError("Need at least three paired seeds from a frozen snapshot")
    arms = FOLLOWUP_ARMS if followup else ARMS
    splits = (*SPLITS, PRESSURE_SPLIT) if followup else SPLITS
    selective_split = PRESSURE_SPLIT if followup else "selective_overwrite"
    clock_splits = tuple(split for split in splits if split.startswith("clock_"))
    for seed, group in cohort.items():
        if set(group) != set(arms):
            raise ValueError(f"Incomplete arms for {seed}")
        for key in ("train_sha256", "held_sha256", "updates", "batch", "lr", "eval_size"):
            if len({row[key] for row in group.values()}) != 1:
                raise ValueError(f"Unpaired {key} for {seed}")
        expected_curriculum = "train_pressure" if followup else "train"
        if any(row.get("curriculum", "train") != expected_curriculum or set(row["hard"]) != set(splits)
               for row in group.values()):
            raise ValueError(f"Unexpected curriculum or held-out splits for {seed}")
    seeds = sorted(cohort)
    by_arm = {arm: [cohort[seed][arm] for seed in seeds] for arm in arms}
    scores = {}
    for arm, rows in by_arm.items():
        scores[arm] = dict(
            macro=[statistics.mean(row["hard"][s]["all"]["acc"] for s in splits) for row in rows],
            conflict=[statistics.mean(row["hard"][s]["revision"]["acc"] for s in clock_splits) for row in rows],
            selective=[row["hard"][selective_split]["revision"]["acc"] for row in rows],
            retention=[sum(row["hard"][s]["retention"]["correct"] for s in splits) /
                       sum(row["hard"][s]["retention"]["n"] for s in splits) for row in rows],
            split_means={s: {field: statistics.mean(row["hard"][s][field]["acc"] for row in rows)
                             for field in ("all", "revision", "retention")} for s in splits},
        )
    comparisons = {arm: _paired_summary(scores[arm]["selective"], scores["evidence"]["selective"],
                                         m_family=len(arms) - 1) for arm in arms if arm != "evidence"}
    for arm, p in _holm_adjust({arm: row["p_sign_flip"] for arm, row in comparisons.items()}).items():
        comparisons[arm]["holm_sign_flip_p"] = p
    return dict(seeds=seeds, selective_split=selective_split, scores=scores, selective_vs_evidence=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "train", "summarize"))
    parser.add_argument("--model", choices=FOLLOWUP_ARMS, default="evidence")
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_size, args.seed) <= 0 or args.eval_size % 2 or args.lr <= 0:
        parser.error("Use positive settings and an even evaluation sample count")
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        parser.error("Choose new output paths")
    if args.command == "summarize" and args.rows is None:
        parser.error("Pass the paired row directory")
    torch.set_num_threads(1)
    runner = {"audit": audit, "train": lambda: train(args), "summarize": lambda: summarize(args.rows, args.followup)}
    outcome = dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   torch=torch.__version__, numpy=np.__version__, slurm_job=os.environ.get("SLURM_JOB_ID"),
                   metrics=runner[args.command]())
    _save_json(args.output, outcome)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
