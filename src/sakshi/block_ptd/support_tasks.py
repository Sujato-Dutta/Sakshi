"""Branching proof support, contradictions and selective retraction."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch


class SupportGraph(NamedTuple):
    parents: torch.Tensor
    edge: torch.Tensor
    prior: torch.Tensor
    update: torch.Tensor
    target: torch.Tensor
    depth: torch.Tensor
    downstream: torch.Tensor


def least_support(parents, signs, premises):
    """Least fixed point of independent positive and negative proof support."""
    current = np.asarray(premises, dtype=bool).copy()
    for _ in range(2 * len(current) + 1):
        nxt = current.copy()
        for node, incoming in enumerate(parents):
            for source, sign in zip(incoming, signs[node], strict=True):
                if source >= 0:
                    nxt[node] |= current[source] if sign == 1 else current[source, ::-1]
        if np.array_equal(nxt, current):
            return current
        current = nxt
    raise AssertionError("A monotone two-bit support system exceeded its lattice height")


def sample_support(rng, batch, depth, mode, *, audit=False):
    if depth < 1 or mode not in ("merge", "retract"):
        raise ValueError("Provide a positive depth and a support task")
    count = 4 * (depth + 1)
    rows = []
    for _ in range(batch):
        perm = rng.permutation(count).reshape(depth + 1, 4)
        parent = np.full((count, 2), -1, dtype=np.int64)
        sign = np.ones((count, 2), dtype=np.int64)
        pos = np.zeros(count, dtype=np.int64)
        reached = np.zeros(count, dtype=bool)
        reached[perm[0, 0]] = True
        a, b = np.zeros((count, 2), dtype=bool), np.zeros((count, 2), dtype=bool)
        a[perm[0], rng.integers(0, 2, size=4)] = True
        b[:] = a
        if mode == "merge":
            b[perm[0, 0]] = b[perm[0, 0], ::-1]
        else:
            a[perm[0, 0]] = [True, False]
            a[perm[0, 1]] = [bool(rng.integers(2)), False]
            a[perm[0, 1], 1] = not a[perm[0, 1], 0]
            b[perm[0]] = a[perm[0]]
            b[perm[0, 0]] = False
        prior, target = a.copy(), b.copy()
        for level in range(1, depth + 1):
            for lane, node in enumerate(perm[level]):
                source = perm[level - 1, lane]
                other = perm[level - 1, lane ^ 1]
                # One child always has a single parent. The partner sometimes merges independent paths.
                incoming = [source, other] if lane % 2 and (level == 1 or rng.random() < .65) else [source]
                weights = rng.choice([-1, 1], len(incoming)) if mode == "merge" else np.ones(len(incoming), dtype=np.int64)
                parent[node, :len(incoming)] = incoming
                sign[node, :len(incoming)] = weights
                pos[node] = level
                reached[node] = reached[incoming].any()
                for p, s in zip(incoming, weights, strict=True):
                    prior[node] |= prior[p] if s == 1 else prior[p, ::-1]
                    target[node] |= target[p] if s == 1 else target[p, ::-1]
        if audit:
            assert np.array_equal(prior, least_support(parent, sign, a))
            assert np.array_equal(target, least_support(parent, sign, b))
        rows.append(SupportGraph(parent, sign, prior, b, target, pos, reached))
    return SupportGraph(*(torch.as_tensor(np.stack(col)) for col in zip(*rows, strict=True)))
