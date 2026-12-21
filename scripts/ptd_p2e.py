"""Paired propagation and focal fold interventions for P2-E1."""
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
from sakshi.block_ptd.collective_phase import ARMS, RADIUS, STEP, CollectiveReasoner, fold_force
from sakshi.block_ptd.collective_tasks import sample_chains
from sakshi.block_ptd.tasks import _holm_adjust, _paired_summary


DEPTHS = (4, 8, 16, 32, 64)


def horizon(depth):
    return 4 * depth + 8


def payload(batch):
    return batch.parent, batch.edge, batch.old, batch.root_update


def update_hash(digest, batch):
    for field in batch:
        digest.update(str(tuple(field.shape)).encode())
        digest.update(field.numpy().tobytes())


def audit():
    checks = 0
    for depth in DEPTHS:
        batch = sample_chains(np.random.default_rng(319 + depth), 32, depth, audit=True)
        checks += 2 * batch.target.numel()
    assert .40 * RADIUS**3 > .45 * RADIUS + .46 * RADIUS + .17
    assert 1. - STEP * (.45 + 3 * .55 * RADIUS**2) > 0.
    alpha = torch.linspace(.15, .45, 9, dtype=torch.float64)
    decay = torch.linspace(.4, .55, 9, dtype=torch.float64)
    critical = (alpha / (3 * decay)).sqrt()
    torch.testing.assert_close(-decay * critical.pow(3) + alpha * critical, fold_force(alpha, decay))
    switch = sample_chains(np.random.default_rng(734), 12, 8, audit=True)
    params = {}
    for arm in ARMS:
        torch.manual_seed(981)
        model = CollectiveReasoner(arm).double()
        actual = model(*payload(switch), 4, trace=True)[0]
        old_roots = torch.where(switch.depth == 0, switch.old, 0)
        pre_change = model(switch.parent, switch.edge, switch.old, old_roots, 4, trace=True)[0]
        future = switch.depth[:, None] > torch.arange(1, 5)[None, :, None]
        torch.testing.assert_close(actual[future], pre_change[future], atol=0., rtol=0.)
        loss = F.cross_entropy(actual[:, -1].flatten(0, 1), ((switch.target + 1) // 2).flatten())
        loss.backward()
        counts = sum(p.numel() for p in model.parameters() if p.grad is not None and p.grad.count_nonzero())
        assert counts == sum(p.numel() for p in model.parameters()), arm
        params[arm] = counts
    assert len(set(params.values())) == 1
    return dict(symbolic_labels=checks, active_parameter_counts=params, radius=RADIUS, euler_step=STEP)


def score(logits, batch):
    hit = logits.argmax(-1) == (batch.target > 0)
    changed, nonroot = batch.old != batch.target, batch.depth > 0
    review = changed & nonroot
    terminal = changed & (batch.depth == batch.depth.max())
    steady = ~changed & nonroot
    return dict(revision=float(hit[review].float().mean()), protected=float(hit[steady].float().mean()),
                terminal=float(hit[terminal].float().mean()),
                full_cascade=float((hit | ~review).all(dim=-1).float().mean()))


@torch.inference_mode()
def evaluate(model, batch, depth, *, causal=False):
    logits, residual, fold_cross = model(*payload(batch), horizon(depth), trace=True)
    result = dict(final=score(logits[:, -1], batch), early=score(logits[:, depth + 3], batch),
                  within_label_stability=float((logits[:, -4:].argmax(-1) == logits[:, -1:].argmax(-1)).float().mean()),
                  state_converged=float((residual[batch.depth > 0] < 1e-3).float().mean()))
    if causal:
        # Only intervene at one node per revised chain. Acyclic edges keep its incoming field fixed
        # across block and sham rollouts, which gives exactly equal-magnitude field shifts.
        changed = batch.old != batch.target
        focus = changed & (batch.depth == depth // 2)
        descendants = changed & (batch.depth > depth // 2)

        def effect(predictions, crosses):
            hit = predictions[:, -1].argmax(-1) == (batch.target > 0)
            ever = torch.stack(crosses).any(dim=0).any(dim=-1)
            return dict(descendant_accuracy=float(hit[descendants].float().mean()),
                        focal_fold_fraction=float(ever[focus].float().mean()),
                        protected_accuracy=float(hit[~changed & (batch.depth > 0)].float().mean()))

        effects = {"normal": effect(logits, fold_cross)}
        for condition in ("block", "sham", "monostable"):
            pred, _, crossings = model(*payload(batch), horizon(depth), intervention=condition,
                                       intervention_mask=focus.unsqueeze(-1), trace=True)
            effects[condition] = effect(pred, crossings)
        result["causal"] = effects
    return result


def train(args):
    torch.manual_seed(args.seed)
    model = CollectiveReasoner(args.arm)
    opt = torch.optim.AdamW(model.parameters(), lr=.012, weight_decay=1e-4)
    rng = np.random.default_rng(np.random.SeedSequence([79172, args.seed]))
    train_hash, eval_hash = hashlib.sha256(), hashlib.sha256()
    train_nodes = 0
    start = time.perf_counter()
    for step in range(args.steps):
        depth = int(rng.integers(2, 7))
        batch = sample_chains(rng, args.batch, depth)
        update_hash(train_hash, batch)
        train_nodes += batch.parent.numel() * (horizon(depth) + 4)
        rate = step / max(args.steps - 1, 1)
        opt.param_groups[0]["lr"] = .012 * (.55 + .45 * math.cos(math.pi * rate))
        logits = model(*payload(batch), horizon(depth))
        nonroot = batch.depth > 0
        target = ((batch.target + 1) // 2)[nonroot]
        weights = 1. + (batch.target != batch.old)[nonroot]
        loss = (F.cross_entropy(logits[nonroot], target, reduction="none") * weights).sum() / weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    elapsed = time.perf_counter() - start
    model.eval()
    held = {}
    for depth in DEPTHS:
        rng_eval = np.random.default_rng(np.random.SeedSequence([575552, args.seed, depth]))
        batch = sample_chains(rng_eval, args.eval_size, depth, audit=True)
        update_hash(eval_hash, batch)
        held[depth] = evaluate(model, batch, depth, causal=args.arm == "collective" and depth in (8, 32))
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)
    return dict(arm=args.arm, seed=args.seed, steps=args.steps, batch=args.batch, eval_size=args.eval_size,
                train_node_rounds=train_nodes, train_s=elapsed, loss=float(loss.detach()),
                active_params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                bytes_per_node=model.carried_bytes_per_node, training_hash=train_hash.hexdigest(),
                held_hash=eval_hash.hexdigest(), held=held)


def summarize(folder, seeds):
    rows, commits = {}, set()
    for path in folder.glob("*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        row = document["metrics"]
        key = row["seed"], row["arm"]
        if key in rows:
            raise ValueError(f"Repeated fit {key}")
        rows[key] = row
        commits.add(document["source_commit"])
    if len(commits) != 1 or set(rows) != {(seed, arm) for seed in seeds for arm in ARMS}:
        raise ValueError("Incomplete cohort or mixed source")
    for seed in seeds:
        for field in ("training_hash", "held_hash", "train_node_rounds", "steps", "batch",
                      "eval_size", "active_params", "bytes_per_node"):
            if len({rows[seed, arm][field] for arm in ARMS}) != 1:
                raise ValueError(f"Unpaired {field} at seed {seed}")
    by_depth, macro = {}, {}
    for arm in ARMS:
        by_depth[arm] = {}
        scores = [rows[seed, arm]["held"] for seed in seeds]
        for depth in DEPTHS:
            group = [row[str(depth)] for row in scores]
            by_depth[arm][depth] = {phase: {k: stats.mean(g[phase][k] for g in group) for k in group[0][phase]}
                                    for phase in ("early", "final")}
            by_depth[arm][depth].update({k: stats.mean(x[k] for x in group)
                                         for k in ("state_converged", "within_label_stability")})
            if "causal" in group[0]:
                by_depth[arm][depth]["causal"] = {
                    phase: {k: stats.mean(g["causal"][phase][k] for g in group) for k in values}
                    for phase, values in group[0]["causal"].items()}
        macro[arm] = [stats.mean(row[str(depth)]["final"]["revision"] for depth in DEPTHS[1:]) for row in scores]
    contrasts = {arm: _paired_summary(macro["collective"], macro[arm], m_family=len(ARMS) - 1)
                 for arm in ARMS if arm != "collective"}
    for arm, p in _holm_adjust({arm: row["p_sign_flip"] for arm, row in contrasts.items()}).items():
        contrasts[arm]["holm_sign_flip_p"] = p
    return dict(seeds=seeds, active_params=rows[seeds[0], "collective"]["active_params"],
                bytes_per_node=rows[seeds[0], "collective"]["bytes_per_node"],
                by_depth=by_depth, deep_revision_macro=macro, contrasts=contrasts)


@torch.inference_mode()
def profile(checkpoints, seed):
    """Standalone single-thread timings and an equal-CPU-time propagation pass."""
    depth = 32
    batch = sample_chains(np.random.default_rng(62399), 16, depth, audit=True)
    models, times = {}, {}
    full = horizon(depth)

    def median(model, rounds):
        for _ in range(2):
            model(*payload(batch), rounds)
        elapsed = []
        for _ in range(7):
            start = time.perf_counter()
            model(*payload(batch), rounds)
            elapsed.append(time.perf_counter() - start)
        return stats.median(elapsed)

    for arm in ARMS:
        model = CollectiveReasoner(arm).eval()
        model.load_state_dict(torch.load(checkpoints / f"{seed}_{arm}.pt", map_location="cpu", weights_only=True))
        models[arm] = model
        times[arm] = (median(model, 8), median(model, full))
    budget = min(pair[1] for pair in times.values())
    result = {}
    for arm, model in models.items():
        short, long = times[arm]
        slope = max((long - short) / (full - 8), 1e-6)
        rounds = min(full, max(1, 8 + math.floor((budget - short) / slope)))
        duration = median(model, rounds)
        while rounds > 1 and duration > 1.05 * budget:
            rounds = max(1, min(rounds - 1, int(rounds * budget / duration)))
            duration = median(model, rounds)
        result[arm] = dict(full_seconds=long, budget_rounds=rounds, budget_seconds=duration,
                           quality=score(model(*payload(batch), rounds), batch))
    return dict(seed=seed, depth=depth, node_batch=16, target_seconds=budget, arms=result)


@torch.inference_mode()
def horizon_diagnostic(checkpoints, seeds, eval_size, *, equilibrate=False):
    """Separate slow propagation from failure after a much longer frozen rollout."""
    arms = ("collective", "monostable", "retention")
    diagnostic = {}
    for seed in seeds:
        diagnostic[seed] = {}
        for arm in arms:
            model = CollectiveReasoner(arm).eval()
            model.load_state_dict(torch.load(checkpoints / f"{seed}_{arm}.pt", map_location="cpu", weights_only=True))
            results = {}
            for depth in (8, 32, 64):
                generator = np.random.default_rng(np.random.SeedSequence([575552, seed, depth]))
                batch = sample_chains(generator, eval_size, depth, audit=True)
                state, graph = model.prepare(*payload(batch))
                prior_rounds = 32 * depth + 8 if equilibrate else 4
                for _ in range(prior_rounds):
                    state, _, _ = model.step(state, graph, graph.old_root)
                mask = batch.depth > 0
                prior = model.readout(state).argmax(-1) == (batch.old > 0)
                state = torch.where(graph.roots, graph.new_root, state)
                prior_sign = torch.where(state >= 0., 1., -1.).to(state)
                rounds = [horizon(depth), 8 * depth + 8, 16 * depth + 8, 32 * depth + 8]
                snapshots = {}
                causal = {}
                if equilibrate and depth == 32 and arm == "collective":
                    changed = batch.old != batch.target
                    focal = (batch.depth == depth // 2) & changed
                    descendants = (batch.depth > depth // 2) & changed
                    alternates = {name: state for name in ("block", "sham")}
                    crossed = {name: torch.zeros_like(focal) for name in ("normal", *alternates)}
                else:
                    alternates = {}
                for index in range(1, rounds[-1] + 1):
                    previous = state
                    state, field, fold = model.step(state, graph, graph.new_root)
                    if alternates:
                        restricted = focal.unsqueeze(-1)
                        crossed["normal"] |= (prior_sign * field < -fold).any(dim=-1) & focal
                        for name, alt in alternates.items():
                            alt, adjusted, limit = model.step(alt, graph, graph.new_root, name, prior_sign, restricted)
                            alternates[name] = alt
                            crossed[name] |= (prior_sign * adjusted < -limit).any(dim=-1) & focal
                        if index in (rounds[0], rounds[-1]):
                            causal[index] = {}
                            for name, beliefs in (("normal", state), *alternates.items()):
                                correct = model.readout(beliefs).argmax(-1) == (batch.target > 0)
                                causal[index][name] = dict(descendant_accuracy=float(correct[descendants].float().mean()),
                                                           focal_fold_fraction=float(crossed[name][focal].float().mean()),
                                                           focal_prior_accuracy=float(prior[focal].float().mean()))
                    if index in rounds:
                        residual = (state - previous).abs().amax(dim=-1)
                        snapshots[index] = dict(**score(model.readout(state), batch),
                                                state_converged=float((residual[mask] < 1e-3).float().mean()))
                results[depth] = dict(before_revision=float(prior[mask].float().mean()), snapshots=snapshots,
                                      causal=causal)
            diagnostic[seed][arm] = results
    means = {}
    for arm in arms:
        means[arm] = {}
        for depth in (8, 32, 64):
            evidence = [diagnostic[seed][arm][depth] for seed in seeds]
            means[arm][depth] = dict(
                before_revision=stats.mean(row["before_revision"] for row in evidence),
                snapshots={index: {key: stats.mean(row["snapshots"][index][key] for row in evidence) for key in fields}
                           for index, fields in evidence[0]["snapshots"].items()},
                causal={index: {name: {key: stats.mean(row["causal"][index][name][key] for row in evidence)
                                       for key in values} for name, values in conditions.items()}
                        for index, conditions in evidence[0]["causal"].items()})
    return dict(seeds=seeds, eval_size=eval_size, equilibrated_prior=equilibrate, by_seed=diagnostic, means=means)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "train", "summarize", "profile", "horizon"))
    parser.add_argument("--arm", choices=ARMS, default="collective")
    parser.add_argument("--seed", type=int, default=801)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--eval-size", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rows", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--equilibrate", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or (args.checkpoint and args.checkpoint.exists()):
        parser.error("Choose new output paths")
    if min(args.steps, args.batch, args.eval_size, args.seed) < 1:
        parser.error("All training settings must be positive")
    if args.command == "profile" and args.checkpoints is None:
        parser.error("Provide a checkpoint directory")
    if args.command == "horizon" and (args.checkpoints is None or not args.seeds):
        parser.error("Provide checkpoints and confirmation seeds")
    if args.command == "summarize" and (args.rows is None or not args.seeds or len(set(args.seeds)) < 3):
        parser.error("Provide rows for at least three distinct seeds")
    torch.set_num_threads(1)
    runner = dict(audit=audit, train=lambda: train(args), summarize=lambda: summarize(args.rows, args.seeds),
                  profile=lambda: profile(args.checkpoints, args.seed),
                  horizon=lambda: horizon_diagnostic(args.checkpoints, args.seeds, args.eval_size,
                                                     equilibrate=args.equilibrate))
    outcome = dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   slurm_job=os.environ.get("SLURM_JOB_ID"), torch=torch.__version__, numpy=np.__version__,
                   metrics=runner[args.command]())
    _save_json(args.output, outcome)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
