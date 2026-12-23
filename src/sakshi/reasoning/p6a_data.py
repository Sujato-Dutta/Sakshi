"""Three relational families with syntax-only tensors and offline trace targets."""

from typing import NamedTuple

import numpy as np
import torch

from .p6a_reference import boolean_label, modular_answers, offsets, path_round, relation_tables, unit_reduce


FAMILIES = ('boolean', 'cyclic', 'quantitative')
SPLITS = ('id', 'composition', 'depth', 'structure')
EDGE_WIDTH = 10
NODE_WIDTH = 3
TRACE_STEPS = 3


class Case(NamedTuple):
    family: str
    nodes: tuple
    edges: tuple
    query: tuple
    label: int
    trace: tuple
    depth: int
    provenance: tuple


def boolean_case(rng, hops, split, label):
    chain = list(range(1, hops + 2))
    n = len(chain)
    x = chain[0]
    a, b, c = n + 1, n + 2, n + 3
    if split == 'composition':
        core = [(x, a, b), (x, a, -b), (-a, c), (-c, -a if label != 2 else a)]
        used = n + 3
    else:
        core = [(x, a, b), (x, a, -b), (x, -a, b), (x, -a, -b) if label != 2 else (x, a, b)]
        used = n + 2
    links = [(-i, j) for i, j in zip(chain, chain[1:])]
    if split == 'structure':
        used += 2
        links.extend([(-chain[1], used - 1), (-(used - 1), chain[2]), (-chain[1], used), (-used, used - 1)])
    signs = rng.choice((-1, 1), size=used + 1)

    def rename(literal):
        return int(literal * signs[abs(literal)])

    clauses = tuple(tuple(rename(lit) for lit in clause) for clause in core + links)
    query = rename(chain[-1] * (-1 if label == 1 or (label == 2 and rng.integers(2)) else 1))
    target = boolean_label(clauses, query)
    if target != label or unit_reduce(clauses, (-query if label == 0 else query,)) is None:
        raise RuntimeError('Boolean fixture must require reasoning beyond unit propagation')
    nodes = [0] * used
    edges = []
    for clause in clauses:
        if len(clause) == 3:
            factor = len(nodes)
            nodes.append(1)
            for lit in clause:
                edges.extend([(abs(lit) - 1, factor, int(lit < 0), 1.),
                              (factor, abs(lit) - 1, int(lit < 0) + 2, 1.)])
        else:
            left, right = clause
            edges.extend([(abs(left) - 1, abs(right) - 1, 4 + 2 * int(left < 0) + int(right < 0), 1.),
                          (abs(right) - 1, abs(left) - 1, 4 + 2 * int(right < 0) + int(left < 0), 1.)])
    # Gap in inference is explicit until the query neighborhood includes the root gadget.
    trace = tuple(target if hops + 2 <= 2**step else 2 for step in range(1, TRACE_STEPS + 1))
    return Case('boolean', tuple(nodes), tuple(edges), (abs(query) - 1, abs(query) - 1, float(query > 0)),
                target, trace, hops, (clauses, query))


def offsets_on_path(rng, hops, split, modular):
    values = tuple(range(3)) if modular else (-2, -1, 0, 1, 2)
    held = (1, 2) if modular else (-2, 1)
    for _ in range(1000):
        shifts = rng.choice(values, size=hops).tolist()
        if split == 'composition':
            shifts[:2] = held
            return shifts
        if held not in zip(shifts, shifts[1:]):
            return shifts
    raise RuntimeError('Could not sample a path without the held-out composition')


def cyclic_case(rng, hops, split, label):
    for _ in range(60):
        shifts = offsets_on_path(rng, hops, split, modular=True)
        shared_ambiguity = label == 2 or (label == 1 and rng.integers(2))
        positions = [0, *np.cumsum(shifts).tolist()]
        edges = [(i, i + 1, {delta}) for i, delta in enumerate(shifts)]
        alternate_offset = int(rng.integers(1, 3))
        edges[-1][2].add((shifts[-1] + alternate_offset) % 3)
        # Each route alone allows two endpoint offsets. Only their intersection decides uniqueness.
        n = hops + 1
        alternate = [0, *range(n, n + hops - 1), hops]
        positions.extend(rng.integers(0, 3, size=hops - 1).tolist())
        n += hops - 1
        for i, j in zip(alternate, alternate[1:]):
            difference = (positions[j] - positions[i]) % 3
            options = {difference}
            if j == hops:
                other = alternate_offset if shared_ambiguity else 3 - alternate_offset
                options.add((difference + other) % 3)
            edges.append((i, j, options))
        if split == 'structure':
            for _ in range(2):
                k = int(rng.integers(max(1, hops - 1)))
                positions.append(int(rng.integers(3)))
                edges.extend([(k, n, {(positions[n] - positions[k]) % 3}),
                              (n, k + 1, {(positions[k + 1] - positions[n]) % 3})])
                n += 1
        possible = modular_answers(n, edges, 0, hops)
        candidates = [q for q in range(3) if (0 if possible == {q} else 2 if q in possible else 1) == label]
        if not candidates:
            continue
        value = int(rng.choice(candidates))
        raw = []
        for i, j, allowed in edges:
            for dist in allowed:
                raw.extend(((i, j, dist, 1.), (j, i, (-dist) % 3, 1.)))
        tables = relation_tables(n, edges)
        trace = []
        for _ in range(TRACE_STEPS):
            tables = path_round(tables)
            local = set(np.flatnonzero(tables[0, hops, 0]))
            trace.append(0 if local == {value} else 2 if value in local else 1)
        return Case('cyclic', (0,) * n, tuple(raw), (0, hops, float(value - 1)), label, tuple(trace), hops,
                    tuple((i, j, tuple(sorted(s))) for i, j, s in edges))
    raise RuntimeError('Cannot balance the cyclic fixture')


def quantitative_case(rng, hops, split, label):
    for _ in range(200):
        shifts = offsets_on_path(rng, hops, split, modular=False)
        threshold = int(rng.integers(-3, 4))
        position = sum(shifts)
        edges = [(i, i + 1, delta) for i, delta in enumerate(shifts)]
        n = hops + 1
        if split == 'structure':
            for k in (0, 1):
                increment = int(rng.integers(-2, 3))
                edges.extend([(k, n, increment), (n, k + 1, shifts[k] - increment)])
                n += 1
            edges.append((n, n + 1, int(rng.integers(-2, 3))))
            n += 2
        actual, distance = offsets(n, edges, 0)[hops]
        if actual != position or distance != hops:
            raise RuntimeError('Inconsistent offset fixture')
        calculated = 0 if actual < threshold else 1 if actual > threshold else 2
        if calculated != label:
            continue
        raw = []
        for i, j, delta in edges:
            raw.extend([(i, j, 0, delta / 3.), (j, i, 0, -delta / 3.), (i, j, 1, 1.), (j, i, 1, 1.)])
        trace = tuple(calculated if hops <= 2**step else -1 for step in range(1, TRACE_STEPS + 1))
        return Case('quantitative', (0,) * n, tuple(raw), (0, hops, threshold / 3.), label, trace, hops, tuple(edges))
    raise RuntimeError('Cannot balance the quantitative fixture')


def examples(family, split, seed, count):
    # Each split has the same class proportions regardless of graph size.
    rng = np.random.default_rng(np.random.SeedSequence([284726, FAMILIES.index(family),
                                                      ('train', *SPLITS).index(split), seed]))
    generator = {'boolean': boolean_case, 'cyclic': cyclic_case, 'quantitative': quantitative_case}[family]
    ranges = {'train': (2, 5), 'id': (2, 5), 'composition': (2, 5), 'depth': (6, 9), 'structure': (4, 7)}
    labels = rng.permutation(np.arange(count) % 3)
    result = []
    for label in labels:
        lower, upper = ranges[split]
        item = generator(rng, int(rng.integers(lower, upper)), split, int(label))
        if len(item.nodes) > 32:
            raise RuntimeError('Fixture exceeds the CPU pilot size')
        order = rng.permutation(len(item.nodes)).tolist()
        inverse = np.argsort(order).tolist()
        i, j, context = item.query
        result.append(item._replace(nodes=tuple(item.nodes[k] for k in order),
                                    edges=tuple((inverse[a], inverse[b], t, value) for a, b, t, value in item.edges),
                                    query=(inverse[i], inverse[j], context)))
    return result


class Batch(NamedTuple):
    node: torch.Tensor
    edge: torch.Tensor
    mask: torch.Tensor
    query: torch.Tensor
    context: torch.Tensor
    labels: torch.Tensor
    trace: torch.Tensor


def tensorize(items):
    n = max(len(item.nodes) for item in items)
    node = np.zeros((len(items), n, NODE_WIDTH), dtype=np.float32)
    edge = np.zeros((len(items), n, n, EDGE_WIDTH), dtype=np.float32)
    mask = np.zeros((len(items), n), dtype=bool)
    for batch, item in enumerate(items):
        size = len(item.nodes)
        mask[batch, :size] = True
        node[batch, np.arange(size), list(item.nodes)] = 1.
        node[batch, list(item.query[:2]), 2] = 1.
        for i, j, channel, value in item.edges:
            edge[batch, i, j, channel] += value
        edge[batch, np.arange(size), np.arange(size), 8] = 1.
        edge[batch, item.query[0], item.query[1], 9] = 1.
    return Batch(torch.from_numpy(node), torch.from_numpy(edge), torch.from_numpy(mask),
                 torch.tensor([item.query[:2] for item in items]), torch.tensor([[item.query[2]] for item in items]),
                 torch.tensor([item.label for item in items]), torch.tensor([item.trace for item in items]))
