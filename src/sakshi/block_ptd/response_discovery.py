"""Discover free memory components by explaining observed probe responses."""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage


def cluster_cost(stimulus_sum, response_sum, size):
    """Squared prediction error minus the constant sum of squared responses."""
    return (np.square(stimulus_sum).sum(axis=-1) - 2. * (stimulus_sum * response_sum).sum(axis=-1)) / size


def minimum_tree_cut(x, y, tree):
    """Minimum additive reconstruction cost among cuts of a supplied binary tree."""
    n, probes = x.shape
    if n < 1 or y.shape != x.shape or tree.shape != (n - 1, 2):
        raise ValueError("Expected matching probe arrays and a binary hierarchy")
    x_sum, y_sum = np.zeros((2 * n - 1, probes)), np.zeros((2 * n - 1, probes))
    x_sum[:n], y_sum[:n] = x, y
    sizes = np.ones(2 * n - 1, dtype=int)
    best = np.zeros(2 * n - 1)
    best[:n] = cluster_cost(x, y, 1)
    split = np.zeros(2 * n - 1, dtype=bool)
    for i, (a, b) in enumerate(tree, n):
        x_sum[i], y_sum[i] = x_sum[a] + x_sum[b], y_sum[a] + y_sum[b]
        sizes[i] = sizes[a] + sizes[b]
        merged = cluster_cost(x_sum[i], y_sum[i], sizes[i])
        separated = best[a] + best[b]
        split[i] = separated < merged - 1e-12
        best[i] = min(merged, separated)

    label = np.empty(n, dtype=int)
    pending = [2 * n - 2]
    count = 0
    while pending:
        node = pending.pop()
        if split[node]:
            pending.extend(tree[node - n])
            continue
        descendants = [node]
        while descendants:
            child = descendants.pop()
            if child < n:
                label[child] = count
            else:
                descendants.extend(tree[child - n])
        count += 1
    return label, float(best[-1])


def response_tree(x, y):
    """Build a Ward hierarchy on settled traces, then cut by response error."""
    tree = (linkage(y, method="ward")[:, :2].astype(int) if len(x) > 1 else np.empty((0, 2), dtype=int))
    return minimum_tree_cut(x, y, tree)


def refine_partition(x, y, initial):
    """Take the globally best reassignment among current groups, up to N moves."""
    labels = np.unique(initial, return_inverse=True)[1]
    _, width = x.shape
    count = int(labels.max()) + 1
    xs, ys = np.zeros((count, width)), np.zeros((count, width))
    np.add.at(xs, labels, x)
    np.add.at(ys, labels, y)
    sizes = np.bincount(labels, minlength=count)
    history = [float(cluster_cost(xs, ys, sizes).sum())]
    nodes = np.arange(len(x))
    own_terms = cluster_cost(x, y, 1)
    for _ in nodes:
        numerator = cluster_cost(xs, ys, 1)
        before = numerator / np.maximum(sizes, 1)
        removed = cluster_cost(xs[labels] - x, ys[labels] - y, np.maximum(sizes[labels] - 1, 1))
        remove = np.where(sizes[labels] == 1, 0., removed) - before[labels]
        combined = numerator + own_terms[:, None] + 2. * (x @ (xs - ys).T - y @ xs.T)
        diff = remove[:, None] + combined / (sizes + 1) - before
        diff[:, sizes == 0] = np.inf
        diff[nodes, labels] = np.inf
        i, destination = np.unravel_index(diff.argmin(), diff.shape)
        if diff[i, destination] >= -1e-9:
            break
        source = labels[i]
        xs[source] -= x[i]
        ys[source] -= y[i]
        sizes[source] -= 1
        xs[destination] += x[i]
        ys[destination] += y[i]
        sizes[destination] += 1
        labels[i] = destination
        history.append(float(cluster_cost(xs, ys, np.maximum(sizes, 1)).sum()))
    return np.unique(labels, return_inverse=True)[1], history


def response_delta(residual, lift, change):
    """Per-probe SSE change for a one-mode change, without forming H L^T."""
    return (lift @ lift) * np.square(change) - 2. * (residual @ lift) * change


def deletion_deltas(x, y, right, left, groups):
    modes = x @ left
    residual = y - modes @ right.T
    deltas = np.full(x.shape, np.nan)
    for i, group in enumerate(groups):
        if group >= 0 and (groups == group).sum() > 1:
            weight = left[i, group]
            if weight < 1. - 1e-10:
                difference = weight / (1. - weight) * (modes[:, group] - x[:, i])
                deltas[:, i] = response_delta(residual, right[:, group], difference)
    return deltas


def insertion_coefficient(x, y, right, left, node, mode):
    modes = x @ left
    residual = y - modes @ right.T
    direction = x[:, node] - modes[:, mode]
    lift = right[:, mode]
    energy = (lift @ lift) * (direction @ direction)
    return float(np.clip((residual @ lift) @ direction / max(energy, 1e-12), 0., .8))


def insertion_delta(x, y, right, left, node, mode, coefficient):
    modes = x @ left
    residual = y - modes @ right.T
    difference = coefficient * (x[:, node] - modes[:, mode])
    return response_delta(residual, right[:, mode], difference)


def self_response(stimulus, immediate, steady):
    """Estimate early self-retention relative to the measured settled response."""
    direction = stimulus - steady
    return ((immediate - steady) * direction).sum(axis=0) / np.maximum(1e-12, np.square(direction).sum(axis=0))
