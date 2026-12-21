"""Multi-parent version of the shared P2-E processors."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .collective_phase import CollectiveReasoner, Geometry


def _signed_messages(state, graph):
    batches = torch.arange(state.shape[0], device=state.device)[:, None, None]
    values = state[batches, graph.parent.clamp_min(0)]
    swapped = torch.cat((values[..., 4:], values[..., :4]), dim=-1)
    return torch.where(graph.sign < 0., swapped, values)


class SupportReasoner(CollectiveReasoner):
    def __init__(self, arm):
        super().__init__(arm)
        self.encode = nn.Linear(4, self.width)

    def prepare_support(self, parent, edge, prior, update):
        degree = (parent >= 0).sum(dim=-1, keepdim=True).to(self.encode.weight)
        root = degree == 0

        def encode(bits):
            features = torch.cat((bits.to(degree), root.to(degree), degree / 2.), dim=-1)
            return self.encode(features).tanh()

        context = encode(torch.zeros_like(prior))
        initial = 1.1 * encode(prior)
        new_root = 1.1 * encode(update)
        weights = self.edge.weight / self.edge.weight.abs().sum(dim=-1, keepdim=True).clamp_min(1.)
        static = self.control(self.local(context))
        return initial, Geometry(parent, edge.unsqueeze(-1), root, context, initial, new_root, static, weights)

    def _parent_message(self, state, graph):
        valid = (graph.parent >= 0).unsqueeze(-1)
        parents = (_signed_messages(state, graph) * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1)
        return F.linear(parents, graph.weights)

    def _attention(self, state, graph):
        query, key, value, ff = self.control(self.local(state) + graph.context).chunk(4, dim=-1)
        parent_key = F.linear(_signed_messages(key, graph), graph.weights)
        parent_value = F.linear(_signed_messages(value, graph), graph.weights)
        keys = torch.cat((key.unsqueeze(2), parent_key), dim=2)
        values = torch.cat((value.unsqueeze(2), parent_value), dim=2)
        scores = (query.unsqueeze(2) * keys).sum(-1) / math.sqrt(self.width)
        keep = F.pad(graph.parent >= 0, (1, 0), value=True)
        mixed = (scores.masked_fill(~keep, -torch.inf).softmax(-1).unsqueeze(-1) * values).sum(dim=2)
        residual = F.layer_norm(state + mixed, (self.width,))
        return F.layer_norm(residual + (ff + residual).tanh(), (self.width,))

    def support_forward(self, parent, edge, prior, update, depth, *, extra=False):
        state, graph = self.prepare_support(parent, edge, prior, update)
        for _ in range(2 * depth + 4):
            state, _, _ = self.step(state, graph, graph.old_root)
        old_logits = self.readout(state)
        state = torch.where(graph.roots, graph.new_root, state)
        for _ in range((16 if extra else 4) * depth + 8):
            state, _, _ = self.step(state, graph, graph.new_root)
        return old_logits, self.readout(state)
