"""Exact CPU reference and synchronous local consistency for finite relations."""

from collections import deque

import numpy as np


def compose(left, right):
    return (left.astype(np.int32) @ right.astype(np.int32)) > 0


def path_round(relations):
    """One synchronous path-consistency round on relation tables [i,j,a,b]."""
    revised = relations.copy()
    for k in range(len(relations)):
        revised &= compose(relations[:, k][:, None], relations[k][None, :])
    return revised


def closure(relations):
    current = relations.copy()
    while True:
        revised = path_round(current)
        if np.array_equal(current, revised):
            return current
        current = revised


def relation_tables(n, edges, domain=3):
    tables = np.ones((n, n, domain, domain), dtype=bool)
    tables[np.arange(n), np.arange(n)] = np.eye(domain, dtype=bool)
    a, b = np.indices((domain, domain))
    for i, j, shifts in edges:
        tables[i, j] &= np.isin((b - a) % domain, tuple(shifts))
        tables[j, i] &= tables[i, j].T
    return tables


def solve_tables(tables, fixed=None):
    """Exact finite-domain backtracking with unary forward checking only."""
    n, _, domain, _ = tables.shape
    masks = np.ones((n, domain), dtype=bool)
    for index, value in (fixed or {}).items():
        masks[index] &= np.arange(domain) == value

    def search(options, assigned):
        counts = options.sum(-1)
        if (counts == 0).any():
            return False
        if assigned.all():
            return True
        variable = np.where(assigned, domain + 1, counts).argmin()
        next_assigned = assigned.copy()
        next_assigned[variable] = True
        for value in options[variable].nonzero()[0]:
            compatible = options & tables[variable, :, value, :]
            if search(compatible, next_assigned):
                return True
        return False

    return search(masks, np.zeros(n, dtype=bool))


def modular_answers(n, edges, i, j):
    tables = relation_tables(n, edges)
    if i == j:
        return {0} if solve_tables(tables) else set()
    return {shift for shift in range(3) if solve_tables(tables, {i: 0, j: shift})}


def unit_reduce(clauses, fixed=()):
    assigned = set(fixed)
    remaining = tuple(tuple(dict.fromkeys(c)) for c in clauses)
    while True:
        remaining = tuple(tuple(q for q in c if -q not in assigned) for c in remaining if not assigned.intersection(c))
        if any(len(c) == 0 for c in remaining) or any(-q in assigned for q in assigned):
            return None
        additions = {c[0] for c in remaining if len(c) == 1} - assigned
        if not additions:
            return remaining
        assigned.update(additions)


def sat(clauses, fixed=()):
    remaining = unit_reduce(clauses, fixed)
    if remaining is None:
        return False
    if not remaining:
        return True
    literal = min(remaining, key=len)[0]
    return sat(remaining, (literal,)) or sat(remaining, (-literal,))


def boolean_label(clauses, query):
    positive, negative = sat(clauses, (query,)), sat(clauses, (-query,))
    if not (positive or negative):
        raise ValueError('The query requires satisfiable premises')
    return 2 if positive and negative else (0 if positive else 1)


def offsets(n, edges, source):
    neighbors = [[] for _ in range(n)]
    for i, j, delta in edges:
        neighbors[i].append((j, delta))
        neighbors[j].append((i, -delta))
    reached = {source: (0, 0)}
    queue = deque([source])
    while queue:
        i = queue.popleft()
        offset, hops = reached[i]
        for j, shift in neighbors[i]:
            value = offset + shift
            if j not in reached:
                reached[j] = (value, hops + 1)
                queue.append(j)
            elif reached[j][0] != value:
                raise ValueError('Inconsistent relative offsets')
    return reached


def audit_reference():
    """Independently enumerate CSP witnesses and chain propagation horizons."""
    import itertools

    rng = np.random.default_rng(26921)
    checks = 0
    for n in range(2, 7):
        for _ in range(20):
            edges = [(i, j, set(rng.choice(3, size=int(rng.integers(1, 4)), replace=False).tolist()))
                     for i in range(n) for j in range(i + 1, n) if rng.random() < .45]
            projected = {(x[-1] - x[0]) % 3 for x in itertools.product(range(3), repeat=n)
                         if all((x[j] - x[i]) % 3 in allowed for i, j, allowed in edges)}
            result = modular_answers(n, edges, 0, n - 1)
            if projected != result:
                raise RuntimeError('Exact backtracking disagrees with enumeration')
            changes = closure(relation_tables(n, edges))
            if any(not changes[0, n - 1, 0, v] for v in result):
                raise RuntimeError('Path consistency removed a feasible pair')
            checks += 1
    windows = 0
    for n in range(2, 19):
        relations = relation_tables(n, [(i, i + 1, {1}) for i in range(n - 1)])
        for stage in range(6):
            for i, j in itertools.product(range(n), repeat=2):
                row = relations[i, j, 0]
                expected = np.arange(3) == (j - i) % 3 if abs(j - i) <= 2**stage else np.ones(3, dtype=bool)
                if not np.array_equal(row, expected):
                    raise RuntimeError('Unexpected permutation-chain propagation depth')
                windows += 1
            relations = path_round(relations)
    inequalities = relation_tables(4, [(i, j, {1, 2}) for i, j in itertools.combinations(range(4), 2)])
    if not np.array_equal(path_round(inequalities), inequalities) or solve_tables(inequalities):
        raise RuntimeError('Path consistency limitation fixture failed')
    return {'enumerated_networks': checks, 'chain_pair_round_checks': windows, 'path_consistent_unsat_k4': True}
