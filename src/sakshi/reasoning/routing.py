"""Matrix-free routing for a single frozen query-directed split."""

from typing import NamedTuple

import torch
from torch.func import jvp, vjp


class Route(NamedTuple):
    direction: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    residual: torch.Tensor
    iterations: torch.Tensor
    valid: torch.Tensor
    open: torch.Tensor
    undecided: torch.Tensor


def inner(a, b):
    return (a * b).sum(dim=-1, keepdim=True)


def normalize(g):
    norm = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    valid = norm > 1e-8
    return torch.where(valid, g / norm.clamp_min(1e-8), 0), valid


@torch.no_grad()
def solve_route(residual, z, query_gradient, *, epsilon, gamma, steps, tol=1e-5):
    """Each residual row must depend only on the corresponding workspace row."""
    if epsilon <= 0 or gamma <= 1 or steps < 1 or tol <= 0:
        raise ValueError("Require epsilon > 0, gamma > 1, steps >= 1 and tol > 0")
    g, valid = normalize(query_gradient)
    _, pullback = vjp(residual, z)

    def matvec(v):
        _, jv = jvp(residual, (z,), (v,))
        return v + pullback(jv)[0] / epsilon

    v = torch.zeros_like(g)
    r = p = g
    rr = inner(r, r)
    iterations = torch.zeros_like(rr)
    for _ in range(steps):
        active = rr > tol ** 2
        ap = matvec(p)
        alpha = torch.where(active, rr / inner(p, ap).clamp_min(1e-30), 0)
        v = v + alpha * p
        r = r - alpha * ap
        new_rr = inner(r, r)
        p = r + torch.where(active, new_rr / rr.clamp_min(1e-30), 0) * p
        rr = new_rr
        iterations = iterations + active

    av = matvec(v)
    r = g - av
    b = 2 * inner(g, v) - inner(v, av)
    residual_sq = inner(r, r)
    # Widen the exact-arithmetic bounds by a scale-aware roundoff guard.
    margin = 64 * torch.finfo(z.dtype).eps * (1 + inner(g, v).abs() + inner(v, av).abs())
    lower, upper = b - margin, b + residual_sq + margin
    opened = valid & (gamma * lower > 1)
    undecided = valid & ~opened & (gamma * upper > 1)
    direction = v / inner(g, v).clamp_min(1e-12)
    return Route(direction, lower, upper, residual_sq.sqrt(), iterations, valid, opened, undecided)


def phase_amplitude(chi, gamma, beta):
    """Return the nonnegative query displacement at the frozen minimum."""
    if beta <= 0:
        raise ValueError("Require beta > 0")
    return ((gamma - chi.clamp_min(1e-12).reciprocal()) / beta).clamp_min(0).sqrt()
