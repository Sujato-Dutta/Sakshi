"""Directed extraction and lifting from observed graph responses."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class MemoryFactors(NamedTuple):
    right: torch.Tensor
    left: torch.Tensor
    groups: torch.Tensor

    def extract(self, state):
        return self.left.transpose(-1, -2) @ state

    def lift(self, modes):
        return self.right @ modes

    def restore(self, state, flow):
        modes = self.extract(state)
        return state + self.lift(flow(modes) - modes)


def _ridge(design, response, penalty):
    transposed = design.transpose(-1, -2)
    gram = transposed @ design
    identity = torch.eye(gram.size(-1), dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(gram + penalty * identity, transposed @ response)


def _normalized_nonnegative(x, fallback, dim):
    x = x.clamp_min(0.)
    mass = x.sum(dim=dim, keepdim=True)
    return torch.where(mass > 1e-8, x / mass.clamp_min(1e-8), fallback)


class OwnershipRouter(nn.Module):
    """Discover source groups, then estimate their two directed bases."""

    def __init__(self):
        super().__init__()
        self.log_reliability = nn.Parameter(torch.tensor(1.))
        self.boundary = nn.Parameter(torch.tensor(1.))
        self.source = nn.Linear(3, 1)
        self.log_extract_penalty = nn.Parameter(torch.tensor(-2.))
        self.log_lift_penalty = nn.Parameter(torch.tensor(-2.))

    def prepare(self, stimulus, immediate, steady, quality):
        weights = torch.exp(self.log_reliability.clamp(-4., 4.) * quality)
        weights = (weights / weights.sum(-1, keepdim=True)).sqrt().unsqueeze(-1)
        x, y, z = stimulus * weights, immediate * weights, steady * weights
        features = torch.stack(((x * y).sum(-2), (x * z).sum(-2), z.square().sum(-2)), dim=-1)
        logits = self.source(features).squeeze(-1)
        fingerprints = F.normalize(z, dim=-2).transpose(-1, -2)
        return x, z, fingerprints, logits

    def membership_logits(self, first, second):
        return 18. * ((first * second).sum(-1) - self.boundary.sigmoid())

    def infer_groups(self, fingerprints, candidate):
        """Greedy prototype grouping without constructing an N by N affinity."""
        groups = torch.full_like(candidate, -1, dtype=torch.int64)
        prototypes = []
        for node in candidate.nonzero(as_tuple=True)[0].tolist():
            value = fingerprints[node]
            if prototypes:
                means = F.normalize(torch.stack(prototypes), dim=-1)
                score, best = self.membership_logits(value, means).max(dim=0)
                if score >= 0.:
                    group = int(best)
                    prototypes[group] = prototypes[group] + value
                    groups[node] = group
                    continue
            groups[node] = len(prototypes)
            prototypes.append(value)
        return groups

    def estimate(self, x, z, source, *, uniform=False):
        """Fit factors from a supplied source assignment, e.g. a prediction at inference.

        Each column of source is a nonempty disjoint source class. The masked
        normalized extraction and exact one-hot rows make L^T H the identity.
        """
        size = source.sum(-2, keepdim=True)
        uniform_left = source / size
        prototype = z @ uniform_left
        if uniform:
            left = uniform_left
        else:
            penalty = F.softplus(self.log_extract_penalty) + 1e-4
            present, indices = source.transpose(-1, -2).topk(int(size.max()), dim=-1)
            shape = (*indices.shape, x.size(-2))
            by_group = x.transpose(-1, -2).unsqueeze(-3).expand(*indices.shape[:-1], x.size(-1), x.size(-2))
            design = by_group.gather(-2, indices.unsqueeze(-1).expand(shape)) * present.unsqueeze(-1)
            estimate = _ridge(design.transpose(-1, -2), prototype.transpose(-1, -2).unsqueeze(-1), penalty)
            evidence = torch.zeros_like(source.transpose(-1, -2)).scatter(-1, indices, estimate.squeeze(-1) * present)
            left = _normalized_nonnegative(evidence.transpose(-1, -2), uniform_left, dim=-2)
        right = _ridge(prototype, z, F.softplus(self.log_lift_penalty) + 1e-4).transpose(-1, -2)
        neutral = torch.full_like(right, 1. / source.size(-1))
        right = _normalized_nonnegative(right, neutral, dim=-1)
        right = torch.where(source.sum(-1, keepdim=True) > 0., source, right)
        return right, left

    @torch.inference_mode()
    def discover(self, stimulus, immediate, steady, quality, *, uniform=False):
        x, z, fingerprints, logits = self.prepare(stimulus, immediate, steady, quality)
        groups = self.infer_groups(fingerprints, logits >= 0.)
        count = int(groups.max()) + 1
        if count == 0:
            empty = x.new_zeros((x.size(-1), 0))
            return MemoryFactors(empty, empty, groups)
        source = F.one_hot(groups.clamp_min(0), count).to(x) * (groups >= 0).unsqueeze(-1)
        right, left = self.estimate(x, z, source, uniform=uniform)
        return MemoryFactors(right, left, groups)
