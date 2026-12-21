"""Directed equilibrium transport for nonnegative substochastic constraints."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class Equilibrium:
    particular: np.ndarray
    right: np.ndarray
    left: np.ndarray
    authorized: np.ndarray

    @property
    def nullity(self):
        return self.right.shape[1]

    def reproject(self, previous):
        previous = np.asarray(previous, dtype=float)
        if previous.shape != self.particular.shape or not np.isfinite(previous).all():
            raise ValueError("Supply one finite previous belief per node")
        modes = self.left.T @ previous
        return self.particular + self.right @ (modes * self.authorized)


def directed_equilibrium(weights, grounding, value, *, allow_memory=None):
    """Eliminate transient SCCs and preserve left coordinates on authorized closed classes.

    Rows receive dependencies. A closed, exactly ungrounded stochastic class has
    one free coordinate. Components depending on it inherit its value through
    their own equilibrium equations. Unlicensed classes use the zero solution.
    """
    w = sparse.csr_matrix(weights, dtype=float)
    d, v = (np.asarray(x, dtype=float) for x in (grounding, value))
    n = w.shape[0]
    if n == 0 or w.shape != (n, n) or d.shape != (n,) or v.shape != (n,):
        raise ValueError("Expected a square graph and one grounding coefficient and value per node")
    if (not np.isfinite(w.data).all() or not np.isfinite(d).all() or not np.isfinite(v).all()
            or (w.data < 0).any() or ((d < 0) | (d > 1)).any()):
        raise ValueError("Require finite nonnegative weights and grounding in [0, 1]")
    row_mass = np.asarray(w.sum(axis=1)).ravel()
    if (row_mass > 1. + 1e-12).any():
        raise ValueError("The directed reference requires a substochastic dependency matrix")
    allowed = np.ones(n, dtype=bool) if allow_memory is None else np.asarray(allow_memory, dtype=bool)
    if allowed.shape != (n,):
        raise ValueError("Supply one permission bit per node")

    m = (sparse.diags(1. - d) @ w).tocsr()
    m.eliminate_zeros()
    component_count, labels = connected_components(m, directed=True, connection="strong")
    groups = [[] for _ in range(component_count)]
    for node, label in enumerate(labels):
        groups[label].append(node)
    sources = [set() for _ in groups]
    dependents = [set() for _ in groups]
    rr, cc = m.nonzero()
    for i, j in zip(labels[rr], labels[cc], strict=True):
        if i != j:
            sources[i].add(j)
            dependents[j].add(i)
    closed = [i for i, indices in enumerate(groups) if not sources[i] and np.all(d[indices] == 0.)
              and np.all(np.abs(row_mass[indices] - 1.) <= 32 * np.finfo(float).eps)]
    coordinate = {component: c for c, component in enumerate(closed)}
    p, h, l = np.zeros(n), np.zeros((n, len(closed))), np.zeros((n, len(closed)))
    authorized = np.zeros(len(closed), dtype=bool)
    ready = deque(i for i, required in enumerate(sources) if not required)
    processed = 0
    while ready:
        component = ready.popleft()
        idx = np.asarray(groups[component])
        block = np.eye(len(idx)) - m[idx][:, idx].toarray()
        if component in coordinate:
            c = coordinate[component]
            stationary = block.T.copy()
            stationary[-1] = 1.
            normalizer = np.zeros(len(idx))
            normalizer[-1] = 1.
            l[idx, c] = np.linalg.solve(stationary, normalizer)
            h[idx, c] = 1.
            authorized[c] = allowed[idx].all()
        else:
            right_hand_sides = np.column_stack((d[idx] * v[idx] + m[idx] @ p, m[idx] @ h))
            solved = np.linalg.solve(block, right_hand_sides)
            p[idx], h[idx] = solved[:, 0], solved[:, 1:]
        processed += 1
        for dependent in dependents[component]:
            sources[dependent].remove(component)
            if not sources[dependent]:
                ready.append(dependent)
    if processed != component_count:
        raise RuntimeError("The condensation graph did not admit a dependency order")
    return Equilibrium(p, h, l, authorized)


def revise_invertible(weights, grounding, value, index, new_grounding, new_value):
    """Reference one-row revision. A rank change requires directed_equilibrium."""
    w = np.asarray(weights, dtype=float)
    d, v = np.asarray(grounding, dtype=float), np.asarray(value, dtype=float)
    a = np.eye(len(d)) - (1. - d[:, None]) * w
    basis = np.zeros(len(d))
    basis[index] = 1.
    old, response = np.linalg.solve(a, np.column_stack((d * v, basis))).T
    delta = new_grounding - d[index]
    adjustment = delta * (w[index] @ response)
    factor = 1. + adjustment
    if abs(factor) <= 16. * np.finfo(float).eps * (1. + abs(adjustment)):
        raise np.linalg.LinAlgError("The revised grounding changed rank or is numerically singular")
    rhs_change = new_grounding * new_value - d[index] * v[index]
    return old + response * (rhs_change - delta * (w[index] @ old)) / factor


def functional_equilibrium(parent, grounded, value, previous):
    """Linear-work equilibrium for hard one-predecessor routing and grounded rows."""
    parent = np.asarray(parent, dtype=np.int64)
    mask = np.asarray(grounded, dtype=bool)
    value, previous = (np.asarray(x, dtype=float) for x in (value, previous))
    n = len(parent)
    if any(x.shape != (n,) for x in (parent, mask, value, previous)) or ((parent < 0) | (parent >= n)).any():
        raise ValueError("Supply a valid predecessor and state for every node")
    ancestor = np.full(n, -1, dtype=np.int64)
    free = np.zeros(n, dtype=bool)
    resolved = np.zeros(n)
    ancestor[mask] = np.flatnonzero(mask)
    resolved[mask] = value[mask]
    for start in range(n):
        path, positions = [], {}
        node = start
        while ancestor[node] < 0 and node not in positions:
            positions[node] = len(path)
            path.append(node)
            node = parent[node]
        if ancestor[node] < 0:
            cycle = path[positions[node]:]
            ancestor[node] = node
            resolved[node] = previous[cycle].mean()
            free[node] = True
        source = ancestor[node]
        for index in path:
            ancestor[index] = source
            resolved[index] = resolved[source]
            free[index] = free[source]
    return resolved, ancestor, free
