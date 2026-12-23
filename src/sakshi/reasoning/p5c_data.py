"""CPU counterfactual fixtures and an offline synchronous implication reference."""

from collections import deque

import numpy as np
import torch

from .boolean import IMPLIES, OR, UNKNOWN, VARIABLES, Problem, literal_tokens, reference_label, sample
from .p5b_data import anchored


SPLITS = ('unit', 'resolution', 'connected', 'long', 'distractors')


def implication_graph(clauses):
    graph = {}
    for left, right in clauses:
        graph.setdefault(-left, set()).add(right)
        graph.setdefault(-right, set()).add(left)
    return graph


def distance(graph, start, target):
    todo, visited = deque([(start, 0)]), {start}
    while todo:
        node, depth = todo.popleft()
        if node == target:
            return depth
        for next_node in graph.get(node, ()):
            if next_node not in visited:
                visited.add(next_node)
                todo.append((next_node, depth + 1))
    return None


def synchronous(graph, assumption, rounds, units=()):
    """Explicit reference trace, including the initial round at index zero."""
    reached = {assumption, *units}
    trace = [reached]
    for _ in range(rounds):
        reached = reached.union(*(graph.get(lit, ()) for lit in reached))
        trace.append(reached)
    return trace


def conflict_keys(reached):
    return {lit for lit in reached if lit > 0 and -lit in reached}


def reference(problems, rounds, units=False):
    shape = (len(problems), 3, 2)
    support = np.zeros((*shape, rounds + 1, 2 * VARIABLES), dtype=bool)
    depth = np.full(shape, -1, dtype=np.int64)
    first = np.full(shape, -1, dtype=np.int64)
    for row, problem in enumerate(problems):
        graph = implication_graph(problem.clauses)
        seeds = [a for a, b in problem.clauses if a == b] if units else ()
        for query_index, query in enumerate(problem.queries):
            for direction, assumption in enumerate((query, -query)):
                path_len = distance(graph, assumption, -assumption)
                if path_len is not None:
                    depth[row, query_index, direction] = path_len
                for tick, reached in enumerate(synchronous(graph, assumption, rounds, seeds)):
                    indices = [2 * (abs(lit) - 1) + int(lit < 0) for lit in reached]
                    support[row, query_index, direction, tick, indices] = True
                    if first[row, query_index, direction] < 0 and conflict_keys(reached):
                        first[row, query_index, direction] = tick
    return torch.from_numpy(support.reshape(*shape, rounds + 1, VARIABLES, 2)), torch.from_numpy(depth), torch.from_numpy(first)


def make_problem(rng, clauses, queries, family):
    names = rng.permutation(VARIABLES) + 1
    signs = rng.choice((-1, 1), size=VARIABLES)

    def rename(literal):
        index = abs(literal) - 1
        return int(np.sign(literal) * names[index] * signs[index])

    normalized, tokens = [], []
    for index in rng.permutation(len(clauses)):
        left, right = map(rename, clauses[index])
        if rng.integers(2):
            left, right = right, left
        normalized.append((left, right))
        op = int(rng.choice((OR, IMPLIES)))
        tokens.append((op, *literal_tokens(-left if op == IMPLIES else left), *literal_tokens(right)))
    queries = tuple(rename(queries[index]) for index in rng.permutation(len(queries)))
    labels = tuple(reference_label(tuple(normalized), q) for q in queries)
    if sorted(labels) != [0, 1, UNKNOWN]:
        raise RuntimeError('Expected one query of each class')
    graph = implication_graph(normalized)
    forced = queries[labels.index(0)]
    return Problem(tuple(tokens), tuple(normalized), queries, labels, distance(graph, -forced, forced), family)


def resolution(rng, hops, family):
    forced = list(range(1, 2 + hops))
    free = list(range(hops + 2, 2 * hops + 3))
    a, b, branch_a, branch_b, noise_a, noise_b = range(2 * hops + 3, 2 * hops + 9)
    clauses = [(forced[0], a), (forced[0], -a), (free[0], b), (-free[0], -b)]
    for path, alternate in ((forced, branch_a), (free, branch_b)):
        clauses.extend((-x, y) for x, y in zip(path, path[1:]))
        if family in ('connected', 'diamond', 'distractors') and hops > 1:
            j = int(rng.integers(hops))
            clauses.extend(((-path[j], alternate), (-alternate, path[j + 1])))
    if family in ('connected', 'distractors'):
        clauses.extend(((forced[0], free[int(rng.integers(len(free)))]), (noise_a, -noise_b),
                        (noise_b, -noise_a), (forced[0], noise_a)))
    if family == 'distractors':
        # Attach no new consequence to the queried variables. The antecedent is false.
        start = 2 * hops + 9
        ring = list(range(start, min(VARIABLES + 1, start + 7)))
        clauses.extend((-x, y) for x, y in zip(ring, ring[1:] + ring[:1]))
        clauses.extend((forced[0], z) for z in ring[::2])
        clauses.extend(((free[0], -free[0]), (-noise_a, noise_a)))
    free_sign = int(rng.choice((-1, 1)))
    return make_problem(rng, clauses, (forced[-1], -forced[-1], free_sign * free[-1]), family)


def examples(seed, split, count):
    options = ('train', *SPLITS)
    rng = np.random.default_rng(np.random.SeedSequence([613790, seed, options.index(split)]))
    result = []
    for i in range(count):
        if split == 'unit' or (split == 'train' and i % 4 == 0):
            problem = anchored(rng, int(rng.integers(1, 5)))
        elif split == 'train' and i % 4 == 1:
            problem = sample(rng, int(rng.integers(2, 5)), 'chain')
        else:
            family = ('plain' if i % 2 else 'diamond') if split in ('train', 'resolution', 'long') else split
            if split == 'long':
                hops = int(rng.integers(6, 11))
            elif split in ('connected', 'distractors'):
                hops = int(rng.integers(3, 8))
            else:
                hops = int(rng.integers(1, 5))
            problem = resolution(rng, hops, family)
        result.append(problem)
    return result
