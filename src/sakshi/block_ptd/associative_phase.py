"""Block-associative continuous memory with an optional per-association relay."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .layer import blelloch_exclusive_scan_affine
from .revision_tasks import OBS, OPEN, QUERY, ROLES, VOCAB
from .transport_phase import _soft_scan_affine_mat


MATRIX_ARMS = ("evidence", "threshold", "hysteresis", "adaptive")


def projective_flow(key, rates, drive, duration):
    """Exact constant-control flow in two eigenspaces of a rank-one projector."""
    norm = key.norm(dim=-1, keepdim=True)
    # A degenerate key denotes an empty projected subspace.
    key = torch.where(norm > 1e-8, key / norm.clamp_min(1e-8), 0.)
    projector = key.unsqueeze(-1) * key.unsqueeze(-2)
    slow, fast = torch.exp(-rates * duration).unbind(-1)
    eye = torch.eye(key.shape[-1], device=key.device, dtype=key.dtype)
    a = slow[..., None, None] * eye + (fast - slow)[..., None, None] * projector
    b = ((eye - a) @ drive.unsqueeze(-1)).squeeze(-1)
    return a, b


def scan_evidence(a, b):
    batch, length, roles, dim = b.shape
    transforms = a.transpose(1, 2).reshape(batch * roles, length, dim, dim)
    innovations = b.transpose(1, 2).reshape(batch * roles, length, dim)
    prefix = _soft_scan_affine_mat(transforms, innovations, b.new_zeros(batch * roles, dim))
    return prefix.reshape(batch, roles, length, dim).transpose(1, 2)


def scan_commitment(score, writable, lo, hi, *, hard, temperature, straight_through=False):
    if hard:
        set_high = writable & (score >= hi)
        written = set_high | (writable & (score < lo))
        positions = torch.arange(1, score.size(1) + 1, device=score.device).view(1, -1, 1)
        last = torch.cummax(torch.where(written, positions, 0), dim=1).values
        return F.pad(torch.where(set_high, 1., -1.).to(score.dtype), (0, 0, 1, 0)).gather(1, last)
    up = torch.sigmoid((score - hi) / temperature) * writable
    down = torch.sigmoid((lo - score) / temperature) * writable
    if straight_through:
        # Keep exact set/reset/hold in the forward recurrence and use smooth local gradients.
        up = (writable & (score >= hi)).to(score.dtype) + (up - up.detach())
        down = (writable & (score < lo)).to(score.dtype) + (down - down.detach())
    a, b = 1. - up - down, up - down
    return a * blelloch_exclusive_scan_affine(a, b, torch.zeros_like(score[:, 0])) + b


class AssociativePhase(nn.Module):
    def __init__(self, arm, *, width=20, dim=5, straight_through=False):
        super().__init__()
        if arm not in MATRIX_ARMS:
            raise ValueError(arm)
        self.arm, self.dim = arm, dim
        self.straight_through = straight_through
        self.embedding = nn.Embedding(VOCAB, width)
        self.flow = nn.Linear(width, 2 * dim + 2)
        self.score = nn.Linear(dim, 1)
        self.center = nn.Parameter(torch.zeros(()))
        self.log_gap = nn.Parameter(torch.tensor(-1.5))
        self.adaptive = nn.Linear(width, 2)
        nn.init.zeros_(self.adaptive.weight)
        nn.init.zeros_(self.adaptive.bias)
        self.readout = nn.Sequential(nn.Linear(dim + 1, width), nn.SiLU(), nn.Linear(width, 2))

    def controls(self, tokens, dt):
        hidden = self.embedding(tokens)
        key, drive, rate = self.flow(hidden).split((self.dim, self.dim, 2), dim=-1)
        proposed_a, proposed_b = projective_flow(key, F.softplus(rate), drive.tanh(), dt)
        observation = (tokens >= OBS) & (tokens < QUERY)
        opening = tokens >= OPEN
        query = (tokens >= QUERY) & (tokens < OPEN)
        role = torch.where(opening, tokens - OPEN, (tokens - OBS) // 2)
        role = torch.where(query, tokens - QUERY, role).clamp(0, ROLES - 1)
        address = F.one_hot(role, ROLES).bool()
        update = address & (observation | opening).unsqueeze(-1)
        writable = address & observation.unsqueeze(-1)
        a = torch.where(update[..., None, None], proposed_a.unsqueeze(2),
                        torch.eye(self.dim, device=dt.device, dtype=proposed_a.dtype))
        b = torch.where(update[..., None], proposed_b.unsqueeze(2), 0.)
        return hidden, a, b, role, writable

    def thresholds(self, hidden):
        center, gap = self.center, self.log_gap
        if self.arm == "adaptive":
            offset, spread = self.adaptive(hidden).tanh().unbind(-1)
            center = center + .5 * offset.unsqueeze(-1)
            gap = gap + spread.unsqueeze(-1)
        radius = F.softplus(gap) + .02
        return center - radius, center + radius

    def forward(self, tokens, dt, *, hard=False, temperature=.15, return_trace=False):
        hidden, a, b, role, writable = self.controls(tokens, dt)
        evidence = scan_evidence(a, b)
        score = self.score(evidence).squeeze(-1)
        if self.arm == "evidence":
            phase = score
        elif self.arm == "threshold":
            phase = (score >= self.center).to(score.dtype) * 2. - 1. if hard else (
                (score - self.center) / temperature).tanh()
        else:
            lo, hi = self.thresholds(hidden)
            phase = scan_commitment(score, writable, lo, hi, hard=hard, temperature=temperature,
                                    straight_through=self.training and self.straight_through)

        features = torch.cat((evidence, phase.unsqueeze(-1)), dim=-1)
        selected = features.gather(2, role[..., None, None].expand(-1, -1, 1, features.size(-1))).squeeze(2)
        logits = self.readout(selected)
        return (logits, evidence, phase) if return_trace else logits

    @property
    def carried_values(self):
        return ROLES * (self.dim + int(self.arm in ("hysteresis", "adaptive")))
