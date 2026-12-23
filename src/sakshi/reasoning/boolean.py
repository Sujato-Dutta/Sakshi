"""Raw-token Boolean tasks with offline reference semantics."""

import itertools
from typing import NamedTuple

import numpy as np
import torch

VARIABLES = 32
OR, IMPLIES, POSITIVE, NEGATIVE, PAD = range(1, 6)
FIRST_VAR = 6
VOCABULARY = FIRST_VAR + VARIABLES
ENTAILED, CONTRADICTED, UNKNOWN = range(3)


class Problem(NamedTuple):
    tokens: tuple
    clauses: tuple
    queries: tuple
    labels: tuple
    proof_depth: int
    family: str


def satisfiable(clauses):
    """Independent 2-SAT reference via Kosaraju SCCs."""
    forward, reverse = {}, {}
    for a, b in clauses:
        for left, right in ((-a, b), (-b, a)):
            forward.setdefault(left, []).append(right)
            forward.setdefault(right, [])
            reverse.setdefault(right, []).append(left)
            reverse.setdefault(left, [])

    seen, order = set(), []

    def finish(node):
        if node not in seen:
            seen.add(node)
            for other in forward[node]:
                finish(other)
            order.append(node)

    for node in forward:
        finish(node)
    components = {}

    def assign(node, component):
        if node not in components:
            components[node] = component
            for other in reverse[node]:
                assign(other, component)

    for node in reversed(order):
        assign(node, node)
    return all(components[node] != components[-node] for node in components)


def reference_label(clauses, query):
    if not satisfiable((*clauses, (-query, -query))):
        return ENTAILED
    if not satisfiable((*clauses, (query, query))):
        return CONTRADICTED
    return UNKNOWN


def enumeration_labels(clauses, queries):
    variables = sorted({abs(v) for clause in clauses for v in clause})
    outcomes = [set() for _ in queries]
    for values in itertools.product((False, True), repeat=len(variables)):
        assignment = dict(zip(variables, values))

        def truth(literal):
            return assignment[abs(literal)] == (literal > 0)

        if all(truth(a) or truth(b) for a, b in clauses):
            for query, observed in zip(queries, outcomes):
                observed.add(truth(query))
    return tuple({frozenset({True}): ENTAILED, frozenset({False}): CONTRADICTED,
                  frozenset({True, False}): UNKNOWN}[frozenset(values)] for values in outcomes)


def proof_distance(clauses, query):
    edges = {}
    for a, b in clauses:
        edges.setdefault(-a, set()).add(b)
        edges.setdefault(-b, set()).add(a)
    visited, frontier, depth = {-query}, {-query}, 0
    while frontier:
        if query in frontier:
            return depth
        frontier = set().union(*(edges.get(v, set()) for v in frontier)) - visited
        visited.update(frontier)
        depth += 1
    return None


def literal_tokens(literal):
    return (POSITIVE if literal > 0 else NEGATIVE, FIRST_VAR + abs(literal) - 1)


def sample(rng, length, family):
    if family not in ('chain', 'connected', 'diamond') or not 2 <= length <= 8:
        raise ValueError("Unknown graph family or unsupported chain length")
    forced = list(range(1, length + 1))
    free = list(range(length + 1, 2 * length + 1))
    a, b, c, d, e, f = range(2 * length + 1, 2 * length + 7)
    clauses = [(forced[0], a), (forced[0], -a), (free[0], b), (-free[0], -b), (c, d)]
    for path, side in ((forced, e), (free, f)):
        clauses.extend((-left, right) for left, right in zip(path, path[1:]))
        if family == 'diamond':
            # An additional two-edge route around one link in each chain.
            index = int(rng.integers(len(path) - 1))
            clauses.extend([(-path[index], side), (-side, path[index + 1])])
    if family != 'chain':
        clauses.append((forced[0], free[int(rng.integers(length))]))

    names = rng.permutation(VARIABLES) + 1
    signs = rng.choice((-1, 1), size=VARIABLES)

    def rename(v):
        return int((1 if v > 0 else -1) * signs[abs(v) - 1] * names[abs(v) - 1])

    normalized = []
    tokens = []
    for index in rng.permutation(len(clauses)):
        left, right = map(rename, clauses[index])
        if rng.integers(2):
            left, right = right, left
        normalized.append((left, right))
        op = int(rng.choice((OR, IMPLIES)))
        tokens.append((op, *literal_tokens(-left if op == IMPLIES else left), *literal_tokens(right)))
    target = rename(forced[-1])
    queries = (target, -target, int(rng.choice((-1, 1))) * rename(free[-1]))
    queries = tuple(queries[i] for i in rng.permutation(3))
    labels = tuple(reference_label(tuple(normalized), query) for query in queries)
    if sorted(labels) != [ENTAILED, CONTRADICTED, UNKNOWN]:
        raise RuntimeError("Generator produced an unbalanced query triple")
    return Problem(tuple(tokens), tuple(normalized), queries, labels, proof_distance(normalized, target), family)


def tensorize(problems):
    max_clauses = max(len(p.tokens) for p in problems)
    premises = torch.full((len(problems), max_clauses, 5), PAD, dtype=torch.long)
    for row, problem in enumerate(problems):
        premises[row, :len(problem.tokens)] = torch.tensor(problem.tokens)
    queries = torch.tensor([[literal_tokens(q) for q in p.queries] for p in problems])
    labels = torch.tensor([p.labels for p in problems])
    return premises, queries, labels


def satisfaction_loss(logits, premises, queries, labels):
    """Two candidate worlds for unknown queries, supervised by raw formulas only."""
    probs = logits.sigmoid()
    indices = (premises[..., [2, 4]] - FIRST_VAR).clamp_min(0)
    signs = premises[..., [1, 3]] == POSITIVE
    premise_mask = premises[..., 0] != PAD
    # Gather assignment probabilities by the variable tokens at each literal.
    expanded = indices[:, None, None].expand(-1, probs.shape[1], 2, -1, -1)
    values = probs.gather(-1, expanded.flatten(-2)).unflatten(-1, indices.shape[-2:])
    truths = torch.where(signs[:, None, None], values, 1 - values)
    left, right = truths.unbind(-1)
    left = torch.where((premises[..., 0] == IMPLIES)[:, None, None], 1 - left, left)
    violated = ((1 - left) * (1 - right) * premise_mask[:, None, None]).sum(-1)
    violated = violated / premise_mask.sum(-1)[:, None, None]
    qidx = (queries[..., 1] - FIRST_VAR)[..., None, None].expand(-1, -1, 2, 1)
    qval = probs.gather(-1, qidx).squeeze(-1)
    qval = torch.where((queries[..., 0] == POSITIVE)[..., None], qval, 1 - qval)
    opposite = torch.minimum(qval[..., 0] + 1 - qval[..., 1], 1 - qval[..., 0] + qval[..., 1])
    unknown = labels == UNKNOWN
    return ((violated.sum(-1) + opposite) * unknown).sum() / unknown.sum().clamp_min(1)
