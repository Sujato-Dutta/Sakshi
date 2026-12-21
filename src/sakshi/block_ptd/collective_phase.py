"""Budget-matched local graph processors for collective PTD chain experiments."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("collective", "monostable", "retention", "recurrent_gnn", "deltaproduct", "looped_transformer")
STEP = .17
RADIUS = 1.75


class Geometry(NamedTuple):
    parent: torch.Tensor
    sign: torch.Tensor
    roots: torch.Tensor
    context: torch.Tensor
    old_root: torch.Tensor
    new_root: torch.Tensor
    static: torch.Tensor
    weights: torch.Tensor


def fold_force(alpha, decay):
    """Magnitude of field that annihilates an individual well at fixed incoming state."""
    return 2. * alpha.pow(1.5) / torch.sqrt(27. * decay)


class CollectiveReasoner(nn.Module):
    def __init__(self, arm, width=8):
        super().__init__()
        if arm not in ARMS or width != 8:
            raise ValueError("Use a registered arm and eight carried coordinates")
        self.arm, self.width = arm, width
        self.encode = nn.Linear(3, width)
        self.edge = nn.Linear(width, width, bias=False)
        self.local = nn.Linear(width, width, bias=False)
        self.control = nn.Linear(width, 4 * width)
        self.readout = nn.Linear(width, 2)

    def prepare(self, parent, edge, old, update):
        root = parent < 0
        root_value = root.to(self.encode.weight.dtype)
        edge_value = edge.to(root_value.dtype)

        def features(belief):
            return torch.stack((belief.to(root_value.dtype), root_value, edge_value), dim=-1)

        context = self.encode(features(torch.zeros_like(old))).tanh()
        initial = 1.1 * self.encode(features(old)).tanh()
        old_root = initial
        new_root = 1.1 * self.encode(features(update)).tanh()
        weights = self.edge.weight / self.edge.weight.abs().sum(dim=-1, keepdim=True).clamp_min(1.)
        static = self.control(self.local(context))
        return initial, Geometry(parent.clamp_min(0), edge_value.unsqueeze(-1), root.unsqueeze(-1),
                                 context, old_root, new_root, static, weights)

    def _parent_message(self, state, graph):
        incoming = state.gather(1, graph.parent.unsqueeze(-1).expand_as(state)) * graph.sign
        return F.linear(incoming, graph.weights)

    def _flow(self, state, parent_message, graph, intervention, prior_sign, intervention_mask):
        a, l, coupling, u = graph.static.chunk(4, dim=-1)
        alpha = .15 + .30 * a.sigmoid()
        decay = .40 + .15 * l.sigmoid()
        field = .46 * coupling.sigmoid() * parent_message + .17 * u.tanh()
        fold = fold_force(alpha, decay)
        if intervention in ("block", "sham"):
            shift = prior_sign * (-.98 * fold - prior_sign * field).clamp_min(0.) * intervention_mask
            field = field + (shift if intervention == "block" else -shift)
        linear = -alpha if self.arm == "monostable" or intervention == "monostable" else alpha
        updated = state + STEP * (-decay * state.pow(3) + linear * state + field)
        return updated, field, fold

    def _delta(self, state, controls):
        memory = state.unflatten(-1, (2, 4))
        for step in controls.split(16, dim=-1):
            key = F.normalize(step[..., :2] + step[..., 7:9] + step[..., 14:16].tanh(), dim=-1)
            value = (step[..., 2:6] + step[..., 9:13]).tanh()
            beta = 2. * (step[..., 6:7] + step[..., 13:14]).sigmoid()
            residual = value - (key.unsqueeze(-1) * memory).sum(dim=-2)
            memory = memory + (beta * key).unsqueeze(-1) * residual.unsqueeze(-2)
        return memory.flatten(-2)

    def _attention(self, state, graph):
        features = self.control(self.local(state) + graph.context)
        query, key, value, ff = features.chunk(4, dim=-1)
        parents = graph.parent.unsqueeze(-1).expand_as(state)
        parent_key = F.linear(key.gather(1, parents) * graph.sign, graph.weights)
        parent_value = F.linear(value.gather(1, parents) * graph.sign, graph.weights)
        logits = torch.stack(((query * key).sum(-1), (query * parent_key).sum(-1)), dim=-1) / math.sqrt(self.width)
        attention = logits.softmax(dim=-1)
        mixed = attention[..., :1] * value + attention[..., 1:] * parent_value
        residual = F.layer_norm(state + mixed, (self.width,))
        return F.layer_norm(residual + (ff + residual).tanh(), (self.width,))

    def step(self, state, graph, root_value, intervention=None, prior_sign=None, intervention_mask=None):
        if self.arm == "looped_transformer":
            updated = self._attention(state, graph)
            field, fold = None, None
        else:
            message = self._parent_message(state, graph)
            if self.arm in ("collective", "monostable"):
                updated, field, fold = self._flow(state, message, graph, intervention, prior_sign, intervention_mask)
            else:
                field, fold = None, None
                c = self.control(graph.context + self.local(message))
                if self.arm == "deltaproduct":
                    updated = self._delta(state, c)
                else:
                    a, b, g, h = c.chunk(4, dim=-1)
                    if self.arm == "recurrent_gnn":
                        reset = (b + state).sigmoid()
                        retain = (a + state).sigmoid()
                        candidate = 1.5 * (g + self.local(reset * state) + (1. + h.tanh()) * message).tanh()
                    else:
                        retain = (a + b.tanh() * message).sigmoid()
                        candidate = 1.5 * (g + (1. + h.tanh()) * message).tanh()
                    updated = retain * state + (1. - retain) * candidate
        return torch.where(graph.roots, root_value, updated), field, fold

    def forward(self, parent, edge, old, update, rounds, *, warmup=4, intervention=None,
                intervention_mask=None, trace=False):
        if intervention is not None and self.arm != "collective":
            raise ValueError("The phase intervention requires the cubic arm")
        if intervention in ("block", "sham") and intervention_mask is None:
            raise ValueError("Specify the focal nodes for the field intervention")
        state, graph = self.prepare(parent, edge, old, update)
        for _ in range(warmup):
            state, _, _ = self.step(state, graph, graph.old_root)
        prior_sign = torch.where(state >= 0., 1., -1.).to(state)
        state = torch.where(graph.roots, graph.new_root, state)
        if not trace:
            for _ in range(rounds):
                state, _, _ = self.step(state, graph, graph.new_root, intervention, prior_sign, intervention_mask)
            return self.readout(state)

        previous, snapshots, crossings = state, [], []
        for _ in range(rounds):
            previous = state
            state, field, fold = self.step(state, graph, graph.new_root, intervention, prior_sign, intervention_mask)
            snapshots.append(self.readout(state))
            if field is not None:
                crossed = (prior_sign * field < -fold) & ~graph.roots
                crossings.append(crossed)
        return torch.stack(snapshots, dim=1), (state - previous).abs().amax(dim=-1), crossings

    @property
    def carried_bytes_per_node(self):
        return self.width * self.encode.weight.element_size()
