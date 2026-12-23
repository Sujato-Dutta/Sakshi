"""Boolean development cases and a syntax-only signed incidence parser."""

from typing import NamedTuple

import numpy as np
import torch

from .boolean import (FIRST_VAR, IMPLIES, NEGATIVE, OR, PAD, VARIABLES, Problem, literal_tokens,
                      proof_distance, reference_label, sample)


class Incidence(NamedTuple):
    literals: torch.Tensor
    mask: torch.Tensor
    query: torch.Tensor


def parse(premises, queries):
    """Derive signed incidence from raw clause and query tokens only."""
    variables = (premises[..., [2, 4]] - FIRST_VAR).clamp_min(0)
    negative = premises[..., [1, 3]] == NEGATIVE
    first = negative[..., 0] ^ (premises[..., 0] == IMPLIES)
    literals = 2 * variables + torch.stack((first, negative[..., 1]), -1)
    query = 2 * (queries[..., 1] - FIRST_VAR) + (queries[..., 0] == NEGATIVE)
    return Incidence(literals, premises[..., 0] != PAD, query)


def anchored(rng, hops, diamond=False):
    """Pair structurally matched chains rooted in a fact or a tautology."""
    a = list(range(1, hops + 2))
    b = list(range(hops + 2, 2 * hops + 3))
    noise, extra_a, extra_b = range(2 * hops + 3, 2 * hops + 6)
    clauses = [(a[0], a[0]), (b[0], -b[0]), (noise, b[0]), (a[0], -noise)]
    for path, extra in ((a, extra_a), (b, extra_b)):
        clauses.extend((-x, y) for x, y in zip(path, path[1:]))
        if diamond and hops:
            k = int(rng.integers(hops))
            clauses.extend([(-path[k], extra), (-extra, path[k + 1])])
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
    forced, free = rename(a[-1]), rename(b[-1])
    original = (forced, -forced, int(rng.choice((-1, 1))) * free)
    queries = tuple(original[index] for index in rng.permutation(3))
    labels = tuple(reference_label(tuple(normalized), q) for q in queries)
    if sorted(labels) != [0, 1, 2]:
        raise RuntimeError('Anchored case is missing a query class')
    return Problem(tuple(tokens), tuple(normalized), queries, labels, proof_distance(normalized, forced),
                   'unit-diamond' if diamond else 'unit-chain')


def cases(seed, split, count):
    ids = {'tiny': 0, 'one': 1, 'short': 2, 'long': 3, 'resolution': 4, 'train': 5, 'world_train': 6}
    rng = np.random.default_rng(np.random.SeedSequence([283056, seed, ids[split]]))
    if split == 'resolution':
        return [sample(rng, int(rng.integers(3, 7)), 'diamond' if i % 2 else 'connected') for i in range(count)]
    ranges = {'tiny': (1, 4), 'one': (1, 2), 'short': (2, 5), 'long': (5, 9),
              'train': (1, 5), 'world_train': (1, 5)}
    lo, hi = ranges[split]
    return [anchored(rng, int(rng.integers(lo, hi)), diamond=split == 'long' and i % 2 == 1)
            for i in range(count)]
