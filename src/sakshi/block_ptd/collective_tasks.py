"""Verified premise updates on randomly ordered, signed dependency chains."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch


class Chains(NamedTuple):
    parent: torch.Tensor
    edge: torch.Tensor
    old: torch.Tensor
    root_update: torch.Tensor
    target: torch.Tensor
    depth: torch.Tensor


def solve_chains(parent, edge, premises):
    """Independent topological entailment. Only roots may supply facts."""
    values = [int(v) for v in premises]
    pending = {i for i, p in enumerate(parent) if p >= 0}
    if any(values[i] for i in pending) or any(abs(values[i]) != 1 for i, p in enumerate(parent) if p < 0):
        raise ValueError("Supply one signed fact per root")
    while pending:
        ready = [i for i in pending if values[parent[i]]]
        if not ready:
            raise ValueError("Dependency graph has a cycle or a missing premise")
        for i in ready:
            values[i] = values[parent[i]] * int(edge[i])
        pending.difference_update(ready)
    return values


def sample_chains(rng, batch, depth, *, chains=3, audit=False):
    if depth < 1 or chains < 2 or batch < 1:
        raise ValueError("Use at least two chains and one dependency edge per chain")
    length = depth + 1
    nodes = chains * length
    parents, edges, prior, updates, final, positions = [], [], [], [], [], []
    for _ in range(batch):
        perm = rng.permutation(nodes).reshape(chains, length)
        signs = rng.choice([-1, 1], size=(chains, length))
        old_root = signs[:, 0].copy()
        new_root = old_root.copy()
        changed = int(rng.integers(chains))
        new_root[changed] *= -1
        parents_row, edge_row, old_row, update_row, final_row, depth_row = [np.zeros(nodes, dtype=np.int64) for _ in range(6)]
        parents_row[perm[:, 0]] = -1
        parents_row[perm[:, 1:]] = perm[:, :-1]
        edge_row[perm[:, 1:]] = signs[:, 1:]
        old_row[perm] = np.cumprod(signs, axis=1)
        update_row[perm[:, 0]] = new_root
        new_signs = signs.copy()
        new_signs[:, 0] = new_root
        final_row[perm] = np.cumprod(new_signs, axis=1)
        depth_row[perm] = np.arange(length)
        if audit:
            prior_roots = np.zeros(nodes, dtype=np.int64)
            prior_roots[perm[:, 0]] = old_root
            assert solve_chains(parents_row, edge_row, prior_roots) == old_row.tolist()
            assert solve_chains(parents_row, edge_row, update_row) == final_row.tolist()
        parents.append(parents_row)
        edges.append(edge_row)
        prior.append(old_row)
        updates.append(update_row)
        final.append(final_row)
        positions.append(depth_row)
    return Chains(*(torch.as_tensor(np.stack(field)) for field in (parents, edges, prior, updates, final, positions)))
