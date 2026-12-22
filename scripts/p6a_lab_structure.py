"""Syntax-only two-terminal reduction for the original P6-A cyclic records."""

from collections import defaultdict, deque
from dataclasses import dataclass
import heapq

import numpy as np


SERIAL, PARALLEL = 0, 1


@dataclass(frozen=True)
class Leaf:
    source: int
    target: int
    mask: tuple


@dataclass(frozen=True)
class Merge:
    operator: int
    left: 'Leaf | Merge'
    right: 'Leaf | Merge'


def reverse(expr):
    if isinstance(expr, Leaf):
        return Leaf(expr.target, expr.source, (expr.mask[0], expr.mask[2], expr.mask[1]))
    left, right = reverse(expr.left), reverse(expr.right)
    return Merge(expr.operator, right, left) if expr.operator == SERIAL else Merge(expr.operator, left, right)


def leaves(expr):
    if isinstance(expr, Leaf):
        yield expr
    else:
        yield from leaves(expr.left)
        yield from leaves(expr.right)


def paths(expr):
    """Return the two unbranched routes accepted by the supplied solver."""
    def linear(branch):
        return isinstance(branch, Leaf) or (branch.operator == SERIAL and linear(branch.left) and linear(branch.right))

    if not isinstance(expr, Merge) or expr.operator != PARALLEL or not all(map(linear, (expr.left, expr.right))):
        raise ValueError('expected two directed, internally disjoint routes covering all edges')
    return tuple(tuple(leaves(branch)) for branch in (expr.left, expr.right))


def decode(item):
    """Recover constraint masks from raw syntax and check reverse-offset symmetry."""
    n = len(item.nodes)
    directed = defaultdict(set)
    for i, j, offset, value in item.edges:
        if not (0 <= i < n and 0 <= j < n and i != j and offset in range(3) and value == 1):
            raise ValueError('invalid cyclic offset record')
        directed[i, j].add(offset)
    unique = {}
    for (i, j), offsets in directed.items():
        if directed.get((j, i)) != {(-value) % 3 for value in offsets}:
            raise ValueError('missing or inconsistent inverse offset record')
        unique.setdefault(frozenset((i, j)), Leaf(i, j, tuple(k in offsets for k in range(3))))
    return tuple(unique.values())


def reduce_records(records, source, target, n):
    """Build a binary expression with source-first series folds and stable edge order."""
    adjacency = {i: {} for i in range(n)}
    for rank, edge in enumerate(records):
        adjacency[edge.source][edge.target] = (rank, edge)
        adjacency[edge.target][edge.source] = (rank, reverse(edge))
    distance = {source: 0}
    visit = deque([source])
    while visit:
        i = visit.popleft()
        for j in adjacency[i]:
            if j not in distance:
                distance[j] = distance[i] + 1
                visit.append(j)
    if len(distance) != n or source == target:
        raise ValueError('expected a connected graph with two distinct terminals')

    order = {i: index for index, i in enumerate(distance)}
    ready = []

    def queue(i):
        if i not in (source, target) and len(adjacency[i]) == 2:
            heapq.heappush(ready, (distance[i], order[i], i))

    for i in adjacency:
        queue(i)
    while ready:
        _, _, i = heapq.heappop(ready)
        if len(adjacency[i]) != 2:
            continue
        a, b = sorted(adjacency[i], key=lambda j: (distance[j], order[j]))
        ra, left = adjacency[a].pop(i)
        rb, right = adjacency[i].pop(b)
        adjacency[b].pop(i)
        adjacency[i].clear()
        rank = min(ra, rb)
        expr = Merge(SERIAL, left, right)
        direct = adjacency[a].get(b)
        if direct is not None:
            other_rank, other = direct
            expr = Merge(PARALLEL, other, expr) if other_rank < rank else Merge(PARALLEL, expr, other)
            rank = min(rank, other_rank)
        adjacency[a][b] = (rank, expr)
        adjacency[b][a] = (rank, reverse(expr))
        queue(a)
        queue(b)
    if set(adjacency[source]) != {target} or set(adjacency[target]) != {source} or any(
            edges for i, edges in adjacency.items() if i not in (source, target)):
        raise ValueError('graph does not admit a two-terminal series–parallel reduction')
    return adjacency[source][target][1], distance[target]


def parse(item):
    records = decode(item)
    expr, distance = reduce_records(records, *item.query[:2], len(item.nodes))
    if len(tuple(leaves(expr))) != len(records):
        raise ValueError('the reduction did not retain every constraint')
    return expr, distance


def expression_case(item, expr):
    """Encode the same expression for the unchanged P6-A neural interfaces.

    Leaves connect to their original endpoints with channels 0–2. Internal
    tree links use channels 3–6 for left/right child and serial/parallel;
    channel 7 links the root to both query terminals.
    """
    nodes = list(item.nodes)
    edges = []

    def build(branch):
        index = len(nodes)
        nodes.append(1)
        if isinstance(branch, Leaf):
            for offset, allowed in enumerate(branch.mask):
                if allowed:
                    edges.extend(((branch.source, index, offset, 1.), (index, branch.source, offset, 1.),
                                  (index, branch.target, (-offset) % 3, 1.),
                                  (branch.target, index, (-offset) % 3, 1.)))
        else:
            for side, child in enumerate((branch.left, branch.right)):
                child_index = build(child)
                channel = 3 + 2 * branch.operator + side
                edges.extend(((index, child_index, channel, 1.), (child_index, index, channel, 1.)))
        return index

    root = build(expr)
    for terminal in item.query[:2]:
        edges.extend(((terminal, root, 7, 1.), (root, terminal, 7, 1.)))
    # Keep the original relation records and the original ordered query endpoints.
    return item._replace(nodes=tuple(nodes), edges=(*item.edges, *edges))


def flatten(expr):
    """Return the postorder operation schedule and its primitive masks."""
    program, masks = [], []

    def visit(branch):
        if isinstance(branch, Leaf):
            program.append((None, len(masks), None))
            masks.append(branch.mask)
        else:
            left, right = visit(branch.left), visit(branch.right)
            program.append((branch.operator, left, right))
        return len(program) - 1

    visit(expr)
    return tuple(program), np.asarray(masks, dtype=np.float64)
