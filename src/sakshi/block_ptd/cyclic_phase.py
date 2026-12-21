"""Locally stable cubic coordinates coupled around directed cycles."""
from __future__ import annotations

import torch
from torch import nn


RING_ARMS = ("feedback_phase", "monostable", "retention", "recurrent_gnn")
DT = .10


def ring_jacobian(state, damping, cubic, coupling, edge=None):
    """Exact Jacobian of a one-predecessor ring, with self-coupling excluded."""
    count = state.numel()
    if count < 2:
        raise ValueError("A cycle must contain at least two distinct nodes")
    diag = torch.diag(-damping - 3. * cubic * state.square())
    source = (torch.arange(count, device=state.device) - 1) % count
    transport = torch.eye(count, dtype=state.dtype, device=state.device)[source]
    if edge is not None:
        transport = edge.unsqueeze(-1) * transport
    return diag + coupling * transport


def cubic_step(state, drive, damping, cubic, coupling, gain, edge=1.):
    incoming = state.roll(1, dims=-1) * edge
    return state + DT * (-damping * state - cubic * state.pow(3) + coupling * incoming + gain * drive)


class RingReviser(nn.Module):
    """Four learned scalars and one FP32 state value per node in each arm."""

    def __init__(self, arm):
        super().__init__()
        if arm not in RING_ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.cells = nn.Parameter(torch.zeros(4))

    def coefficients(self):
        a, ell, k, g = self.cells.sigmoid().unbind()
        damping = .25 + .40 * a
        cubic = .35 + .25 * ell
        coupling = .20 + .80 * k if self.arm == "feedback_phase" else damping * (.05 + .94 * k)
        gain = .35 + .90 * g
        return damping, cubic, coupling, gain

    def forward(self, old, pulse, ringsize, pulse_rounds, hold_rounds):
        if ringsize < 2 or old.shape != pulse.shape or old.size(-1) != ringsize:
            raise ValueError("Expected matching signed priors and pulse arrays on nontrivial rings")
        state = old * .55
        a, b, c, d = self.cells.unbind()
        phase = self.arm in ("feedback_phase", "monostable")
        coeffs = self.coefficients() if phase else None
        silent = torch.zeros_like(pulse)
        for t in range(pulse_rounds + hold_rounds):
            drive = pulse if t < pulse_rounds else silent
            if phase:
                state = cubic_step(state, drive, *coeffs)
            else:
                parent = state.roll(1, dims=-1)
                gate = (a + b * drive.abs()).sigmoid()
                if self.arm == "retention":
                    mixture = c.sigmoid()
                    update = (1. - mixture) * state + mixture * parent + (d.sigmoid() + .25) * drive
                else:
                    update = ((.5 + c.sigmoid()) * parent + b * state + (.35 + d.sigmoid()) * drive).tanh()
                state = state + gate * (update - state)
        return state
