"""Structured known-graph NS-PTD prototypes for ring memory and DAG support."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


NULL_ARMS = ("equilibrium", "continuous", "null_phase", "recurrent_gnn")
CLOCK = .10


def cubic_flow(x, alpha, duration, *, beta=None):
    """Unforced cubic flow with fixed coefficients, alpha >= 0 and beta >= 0.

    The default beta = alpha fixes the normalized memory wells at +/-1.
    """
    alpha = torch.as_tensor(alpha, dtype=x.dtype, device=x.device)
    log_decay = -2. * alpha * duration
    decay = log_decay.exp()
    growth = -log_decay.expm1()
    if beta is not None:
        positive = alpha != 0.
        divisor = torch.where(positive, alpha, 1.)
        growth = beta * torch.where(positive, growth / divisor, 2. * duration)
    denominator = (decay + growth * x.square()).clamp_min(torch.finfo(x.dtype).tiny)
    return x * denominator.rsqrt()


def piecewise_flow(x, alpha, duration, *, amplitude=1.):
    """Restore within the signed basin with the cubic's local contraction."""
    alpha = torch.as_tensor(alpha, dtype=x.dtype, device=x.device)
    move = -(-2. * alpha * duration).expm1()
    return x + move * (amplitude * x.sign() - x)


class RingNullMemory(nn.Module):
    """One authorized free mode per ungrounded ring, using the exact structured solve.

    The raw pulse is held constant during the advertised pulse window. All arms
    receive it. An accepted grounding makes the selected ring constant, and the
    old free mode then has no state update. Noise, when supplied, is a shared
    componentwise disturbance of carried state during the silent hold.
    """

    def __init__(self, arm):
        super().__init__()
        if arm not in (*NULL_ARMS, "piecewise"):
            raise ValueError(arm)
        self.arm = arm
        initial = (0., 0., 0., 0.) if arm == "recurrent_gnn" else (1.4, 0., 0., .35)
        self.cells = nn.Parameter(torch.tensor(initial))

    def _accept(self, pulse):
        # The pilot has at most one source per ring. A max-reduction finds it
        # from the raw observation rather than using the evaluation target mask.
        chosen = pulse.abs().argmax(dim=-1, keepdim=True)
        cue = pulse.gather(-1, chosen)
        center, slope, write, rate = self.cells.unbind()
        raw = (2. + 8. * slope.sigmoid()) * (cue.abs() - 1.5 * center.sigmoid())
        hard = (raw >= 0.) & (cue != 0.)
        probability = raw.sigmoid() * (cue != 0.)
        gate = hard.to(cue.dtype) + (probability - probability.detach()) if self.training else hard.to(cue.dtype)
        value = (cue * (1. + 2. * write.sigmoid() + .3 * rate.sigmoid())).tanh()
        return gate, value

    def _hold(self, state, duration):
        if self.arm in ("null_phase", "piecewise"):
            flow = cubic_flow if self.arm == "null_phase" else piecewise_flow
            return flow(state, .08 + .6 * self.cells[-1].sigmoid(), CLOCK * duration)
        if self.arm == "continuous":
            # Zero damping is available, so the control can keep exact line memory.
            damping = .08 * self.cells[-1].relu()
            return state * torch.exp(-damping * CLOCK * duration)
        return torch.zeros_like(state)

    def _gnn(self, old, pulse, pulses, hold, disturbances):
        state = old * .55
        a, b, c, d = self.cells.unbind()
        silent = torch.zeros_like(pulse)
        for t in range(pulses + hold):
            drive = pulse if t < pulses else silent
            gate = (a + b * drive.abs()).sigmoid()
            value = ((.5 + c.sigmoid()) * state.roll(1, dims=-1) + b * state + (.35 + d.sigmoid()) * drive).tanh()
            state = state + gate * (value - state)
            if t - pulses + 1 in disturbances:
                state = (state + disturbances[t - pulses + 1]).clamp(-1., 1.)
        return state

    def forward(self, old, pulse, pulses, hold, *, disturbances=None, return_acceptance=False):
        noise = {} if disturbances is None else disturbances
        if self.arm == "recurrent_gnn":
            return self._gnn(old, pulse, pulses, hold, noise)
        accept, revised = self._accept(pulse)
        prior = .55 * old.mean(dim=-1, keepdim=True)
        if self.arm == "equilibrium":
            state = (accept * revised) if hold == 0 else accept * revised * 0.
        else:
            # Compute the constrained pulse equilibrium, then transport it to the
            # released ring's left coordinate. The phase runs only if ungrounded.
            state = accept * revised + (1. - accept) * self._hold(prior, pulses)
            previous = 0
            for tick, impulse in sorted(noise.items()):
                state = (self._hold(state, tick - previous) + impulse.mean(-1, keepdim=True)).clamp(-1., 1.)
                previous = tick
            state = self._hold(state, hold - previous)
        output = state.expand_as(old)
        return (output, accept) if return_acceptance else output


def support_plan(parent):
    """Derive a batched topological schedule from the public parent indices."""
    known = (parent < 0).all(dim=-1)
    remaining = ~known
    plan = []
    for _ in range(parent.shape[1]):
        if not remaining.any():
            return plan
        predecessor_known = known.gather(1, parent.clamp_min(0).flatten(1)).reshape_as(parent)
        ready = remaining & (predecessor_known | (parent < 0)).all(dim=-1)
        if not ready.any():
            raise ValueError("The proof solver requires an acyclic supplied graph")
        nodes = ready.nonzero(as_tuple=True)
        plan.append(nodes)
        known = known | ready
        remaining = remaining & ~ready
    raise ValueError("The proof solver could not order all nodes")


class SupportEquilibrium(nn.Module):
    """Positive proof counts on the signed two-channel DAG of P2-E2/E3.

    Verified roots, including withdrawn roots with zero support, are grounded.
    The triangular system is full rank, so the three constraint arms share
    these exact predictions and have no independent phase state.
    """

    def __init__(self):
        super().__init__()
        self.edge_gain = nn.Parameter(torch.tensor(.2))
        self.threshold = nn.Parameter(torch.tensor(-.8))
        self.sensitivity = nn.Parameter(torch.tensor(.6))

    def forward(self, parent, signs, update):
        evidence = update.to(self.edge_gain)
        transfer = .85 + .30 * self.edge_gain.sigmoid()
        for batch, node in support_plan(parent):
            incoming = parent[batch, node]
            values = evidence[batch[:, None], incoming.clamp_min(0)]
            values = torch.where((signs[batch, node] < 0).unsqueeze(-1), values.flip(-1), values)
            count = (values * (incoming >= 0).unsqueeze(-1)).sum(dim=1) * transfer
            evidence = evidence.index_put((batch, node), count)
        return (1. + F.softplus(self.sensitivity)) * (evidence.log1p() - self.threshold.sigmoid())
