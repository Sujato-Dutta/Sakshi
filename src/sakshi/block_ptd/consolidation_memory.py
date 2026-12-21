"""Equal-capacity addressed memories for P2-D."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .associative_phase import projective_flow
from .interference_tasks import ENTITIES, GAP, OBSERVE, SLOTS, START
from .layer import blelloch_exclusive_scan_affine
from .transport_phase import _soft_scan_affine_mat


ARMS = ("evidence", "two_continuous", "retention_gate", "binary", "adaptive", "deltaproduct")
VALUES_PER_SLOT = 8


def _projected_block(controls, elapsed, size):
    drive = controls[..., :size].tanh().unsqueeze(2)
    key = controls[..., size:]
    key = torch.cat((key, key[..., :size - key.size(-1)]), dim=-1)
    rates = F.softplus(key[..., :2]).unsqueeze(2)
    return projective_flow(key.unsqueeze(2), rates, drive, elapsed)


def _parallel_state(a, b):
    batch, length, slots, rows, cols = b.shape
    a = a.transpose(1, 2).reshape(batch * slots, length, rows, rows)
    b = b.transpose(1, 2).reshape(batch * slots, length, rows, cols)
    out = _soft_scan_affine_mat(a, b, b.new_zeros(batch * slots, rows, cols))
    return out.reshape(batch, slots, length, rows, cols).transpose(1, 2)


def _delta_affine(controls, elapsed):
    """The ordered, two-step Householder update on each publicly addressed slot."""
    eye = torch.eye(2, device=controls.device, dtype=controls.dtype)
    a = eye
    b = controls.new_zeros(2, 4)
    for step in controls.split(7, dim=-1):
        raw_key, raw_value, rate = step.split((2, 4, 1), dim=-1)
        key = F.normalize(raw_key, dim=-1).unsqueeze(2)
        value = raw_value.tanh().unsqueeze(2)
        beta = rate.sigmoid().unsqueeze(2) * elapsed.clamp(0., 2.)
        transform = eye - beta.unsqueeze(-1) * (key.unsqueeze(-1) @ key.unsqueeze(-2))
        innovation = beta.unsqueeze(-1) * (key.unsqueeze(-1) @ value.unsqueeze(-2))
        a, b = transform @ a, transform @ b + innovation
    return a, b


def _commit(evidence, controls, writable, adaptive, train):
    score = evidence[..., 0]
    center, gate = controls[..., -2:].unsqueeze(2).unbind(-1)
    signed = score - .5 * center.tanh()
    if adaptive:
        radius = .04 + .45 * gate.sigmoid()
        up_score, down_score = signed - radius, -signed - radius
    else:
        # A learned write decision is separate from the sign of the proposed belief.
        accept = evidence[..., 1] + .5 * gate.tanh()
        up_score, down_score = torch.minimum(accept, signed), torch.minimum(accept, -signed)
    up = (up_score >= 0.) & writable
    down = (down_score > 0.) & writable
    if not train:
        positions = torch.arange(1, score.size(1) + 1, device=score.device).view(1, -1, 1)
        last = torch.cummax(torch.where(up | down, positions, 0), dim=1).values
        return F.pad(torch.where(up, 1., -1.).to(score.dtype), (0, 0, 1, 0)).gather(1, last)
    smooth_up = (up_score / .15).sigmoid() * writable
    smooth_down = (down_score / .15).sigmoid() * writable
    p = up.to(score.dtype) + (smooth_up - smooth_up.detach())
    n = down.to(score.dtype) + (smooth_down - smooth_down.detach())
    carry, add = 1. - p - n, p - n
    return carry * blelloch_exclusive_scan_affine(carry, add, torch.zeros_like(score[:, 0])) + add


class ConsolidationMemory(nn.Module):
    """The same public router, controller, query projection and readout for every arm."""

    def __init__(self, arm, width=24):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.encoder = nn.Sequential(nn.Linear(GAP + 1 + ENTITIES + 2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.controls = nn.Linear(width, 14)
        self.query = nn.Linear(width, 2)
        self.readout = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, 2))

    def memory_inputs(self, event, address, value, clock):
        one_hot = F.one_hot(event, GAP + 1).to(address.dtype)
        hidden = self.encoder(torch.cat((one_hot, address, value, clock.log1p()), dim=-1))
        routing = address.reshape(*event.shape, -1, SLOTS).sum(dim=-2)
        active = ((event == START) | (event == OBSERVE)).unsqueeze(-1)
        elapsed = (routing * active).unsqueeze(-1) * clock.unsqueeze(2)
        writable = (routing > 0.) & (event == OBSERVE).unsqueeze(-1)
        return hidden, self.controls(hidden), routing, elapsed, writable

    def affine(self, controls, elapsed):
        if self.arm == "deltaproduct":
            return (_delta_affine(controls, elapsed),)
        if self.arm == "two_continuous":
            return tuple((a, b.unsqueeze(-1)) for a, b in
                         (_projected_block(block, elapsed, 4) for block in controls.split(7, dim=-1)))
        if self.arm == "retention_gate":
            drive, gate = controls.split((8, 6), dim=-1)
            rates = F.softplus(torch.cat((gate, gate[..., :2]), dim=-1)).unsqueeze(2)
            retain = torch.exp(-rates * elapsed)
            return ((torch.diag_embed(retain), ((1. - retain) * drive.tanh().unsqueeze(2)).unsqueeze(-1)),)
        if self.arm in ("binary", "adaptive"):
            a, b = _projected_block(controls[..., :12], elapsed, 7)
        else:
            a, b = _projected_block(controls, elapsed, 8)
        return ((a, b.unsqueeze(-1)),)

    def forward(self, event, address, value, clock, *, return_state=False):
        hidden, controls, route, elapsed, writable = self.memory_inputs(event, address, value, clock)
        matrices = [_parallel_state(a, b) for a, b in self.affine(controls, elapsed)]
        state = torch.cat([memory.flatten(-2) for memory in matrices], dim=-1)
        if self.arm in ("binary", "adaptive"):
            commit = _commit(state, controls, writable, self.arm == "adaptive", self.training)
            state = torch.cat((state, commit.unsqueeze(-1)), dim=-1)
        matrix = state.unflatten(-1, (2, 4))
        query = F.normalize(self.query(hidden), dim=-1)
        read = torch.einsum("bts,btk,btskv->btv", route, query, matrix)
        logits = self.readout(torch.cat((read, hidden), dim=-1))
        return (logits, state) if return_state else logits

    @property
    def state_bytes(self):
        return SLOTS * VALUES_PER_SLOT * self.controls.weight.element_size()
