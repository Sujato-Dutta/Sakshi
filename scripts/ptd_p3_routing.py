"""Known-graph-free P3-C bridge from noisy observed transitions to hard routing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from ptd_cyclic import ring_examples
from ptd_p19_suite import ROOT, _save_json
from sakshi.block_ptd.null_phase import cubic_flow
from sakshi.block_ptd.null_space import functional_equilibrium


def observations(rng, batch, size, probes, future):
    nodes = 2 * size
    notation = np.stack([rng.permutation(nodes) for _ in range(batch)])
    inverse = np.argsort(notation, axis=1)
    ring_parent = (np.arange(nodes).reshape(2, size) - np.arange(2)[:, None] * size - 1) % size
    ring_parent = (ring_parent + np.arange(2)[:, None] * size).ravel()
    parent = np.take_along_axis(inverse, ring_parent[notation], axis=1)
    stimulus = rng.choice([-1., 1.], size=(batch, probes + future, nodes))
    quality = rng.integers(0, 2, size=(batch, probes + future))
    chance = np.where(quality == 1, .06, .43)
    flip = rng.random(stimulus.shape) < chance[..., None]
    response = np.take_along_axis(stimulus, parent[:, None], axis=2) * np.where(flip, -1., 1.)
    features = (torch.as_tensor(stimulus, dtype=torch.float32), torch.as_tensor(response, dtype=torch.float32),
                torch.as_tensor(quality, dtype=torch.float32))
    return features, parent, notation


class TransitionRouter(nn.Module):
    """Learn which parts of a transition history reliably identify a predecessor."""

    def __init__(self):
        super().__init__()
        self.log_ratio = nn.Parameter(torch.zeros(()))
        self.sharpness = nn.Parameter(torch.tensor(2.))

    def scores(self, stimulus, response, quality, *, reference=None):
        if reference == "correlation":
            scale = torch.ones_like(quality)
        elif reference == "known_noise":
            scale = torch.where(quality > .5, 2.751535, .281851)
        else:
            scale = torch.exp(self.log_ratio.clamp(-5., 5.) * quality)
        scale = scale / scale.sum(dim=1, keepdim=True)
        logits = (response * scale.unsqueeze(-1)).transpose(1, 2) @ stimulus
        diagonal = torch.eye(stimulus.shape[-1], dtype=torch.bool)
        return logits.masked_fill(diagonal, -100.)


def fit(seed, steps):
    model = TransitionRouter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.05, weight_decay=0.)
    rng = np.random.default_rng(np.random.SeedSequence([731029, seed]))
    for _ in range(steps):
        size = int(rng.choice([4, 6, 8]))
        s, y, q = observations(rng, 16, size, 16, 6)[0]
        scores = model.scores(s[:, :16], y[:, :16], q[:, :16])
        weighted = (scores * (1. + F.softplus(model.sharpness))).softmax(-1)
        predicted = weighted @ s[:, 16:].transpose(1, 2)
        residual = (predicted - y[:, 16:].transpose(1, 2)).square()
        loss = (residual * (1. + q[:, None, 16:])).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model


def revision_for_graph(parent, old, cue, gate, expected):
    start = time.perf_counter()
    accept = np.abs(cue) >= float(1.5 * gate[0].sigmoid())
    observed = np.tanh(cue * float(1. + 2. * gate[2].sigmoid() + .3 * gate[3].sigmoid()))
    alpha = .08 + .6 * gate[3].sigmoid()
    settled, groups, post_nullities = [], [], []
    for p, accepted, v, prior in zip(parent, accept, observed, old, strict=True):
        held, held_groups, held_free = functional_equilibrium(p, accepted, v, prior * .55)
        held[held_free] = cubic_flow(torch.from_numpy(held[held_free]), alpha, 2.4).numpy()
        post_nullities.append(len(np.unique(held_groups[held_free])))
        result, component, _ = functional_equilibrium(p, np.zeros_like(accepted), v, held)
        settled.append(result)
        groups.append(component)
    silent_duration = .1 * (12 * (parent.shape[1] // 2) + 16)
    state = cubic_flow(torch.as_tensor(np.stack(settled)), alpha, silent_duration).numpy()
    elapsed = (time.perf_counter() - start) * 1000.
    correct = state * expected > .1
    return correct, np.stack(groups), np.array(post_nullities), elapsed


@torch.inference_mode()
def evaluate(router, seed, gate, *, match=False):
    result = {}
    rng = np.random.default_rng(np.random.SeedSequence([531347, seed]))
    for size in (6, 12, 24):
        reports = {}
        for probes in (12, 24, 48):
            (s, y, q), parent, perm = observations(rng, 96, size, probes, 0)
            (old, pulse, target), _ = ring_examples(rng, 96, size)
            old, pulse, target = [np.take_along_axis(x.flatten(1).numpy(), perm, axis=1) for x in (old, pulse, target)]
            split = old != target
            groups = perm // size
            desired_relation = groups[:, :, None] == groups[:, None, :]
            row = {}
            choices = (("learned", None), ("correlation", "correlation"), ("known_noise", "known_noise"), ("oracle", "oracle"))
            if match:
                choices = (*choices, ("bijective_replay", None))
            for label, ref in choices:
                begin = time.perf_counter()
                if ref == "oracle":
                    predicted = parent
                else:
                    scores = router.scores(s, y, q, reference=ref)
                    if label == "bijective_replay":
                        predicted = np.stack([linear_sum_assignment(matrix, maximize=True)[1]
                                              for matrix in scores.numpy()])
                    else:
                        predicted = scores.argmax(-1).numpy()
                routing_ms = (time.perf_counter() - begin) * 1000.
                correct, inferred_groups, free, solver_ms = revision_for_graph(predicted, old, pulse, gate, target)
                inferred_relation = inferred_groups[:, :, None] == inferred_groups[:, None, :]
                row[label] = dict(edge_accuracy=float((predicted == parent).mean()),
                                  partition_exact=float((inferred_relation == desired_relation).all(axis=(1, 2)).mean()),
                                  one_remaining_mode=float((free == 1).mean()), protected=float(correct[~split].mean()),
                                  revision=float(correct[split].mean()), routing_ms=routing_ms, solver_ms=solver_ms)
            reports[probes] = row
        result[size] = reports
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--gate-row", type=Path, required=True)
    parser.add_argument("--replay-row", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Use a positive training budget and a fresh output")
    torch.set_num_threads(1)
    trained = json.loads(args.gate_row.read_text(encoding="utf-8"))
    if trained["metrics"]["arm"] != "null_phase":
        parser.error("Use a frozen NS-PTD grounding record")
    gate = torch.tensor(trained["metrics"]["weights"])
    if args.replay_row is None:
        router = fit(args.seed, args.steps)
    else:
        frozen = json.loads(args.replay_row.read_text(encoding="utf-8"))["metrics"]
        if frozen["seed"] != args.seed or frozen["gate_seed"] != trained["metrics"]["seed"]:
            parser.error("Replay must use the original evaluation and grounding seeds")
        router = TransitionRouter()
        with torch.no_grad():
            router.log_ratio.fill_(frozen["learned_log_ratio"])
    summary = dict(seed=args.seed, gate_seed=trained["metrics"]["seed"], learned_log_ratio=float(router.log_ratio.detach()),
                   results=evaluate(router, args.seed, gate, match=args.replay_row is not None))
    _save_json(args.output, dict(metrics=summary, source_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()))
    print(args.output, flush=True)
