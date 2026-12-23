"""Tied, name-equivariant literal and clause workspaces for P5-B."""

import torch
from torch import nn

from .boolean import VARIABLES
from .p5b_data import parse


def gather(states, index):
    batch = torch.arange(len(index), device=index.device).reshape((-1,) + (1,) * (index.ndim - 1))
    return states[batch, index]


def aggregate(messages, literal, mask, reduction='sum'):
    batch, _, _, width = messages.shape
    index = literal.flatten(1).unsqueeze(-1).expand(-1, -1, width)
    value = (messages * mask[..., None, None]).flatten(1, 2)
    empty = value.new_zeros(batch, 2 * VARIABLES, width)
    if reduction == 'amax':
        return empty.scatter_reduce(1, index, value, reduce='amax', include_self=True)
    return empty.scatter_add(1, index, value)


class VariableWorkspace(nn.Module):
    """Each variable stores two signed channels, shared by every occurrence."""

    def __init__(self, width=12):
        super().__init__()
        self.width = width
        self.clause = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.GRUCell(3 * width + 1, width)
        self.seed_strength = nn.Parameter(torch.tensor(2.))
        self.relay = nn.Linear(width, 1)

    def forward(self, inc, steps):
        ids, mask, _ = inc
        unit = (ids[..., 0] == ids[..., 1]) & mask
        distinct = mask & ~unit
        unit_slots = unit[..., None, None].expand(-1, -1, 2, 1).float()
        support = aggregate(unit_slots, ids, mask, 'amax') * self.seed_strength.sigmoid()
        evidence = support
        h = evidence.new_zeros(len(ids), 2 * VARIABLES, self.width)
        complement = torch.arange(2 * VARIABLES, device=ids.device) ^ 1
        for _ in range(steps):
            # Each disjunction exposes both syntactic implication directions.
            source = ids.flip(-1) ^ 1
            target_context = gather(h, ids)
            source_context = gather(h, source)
            source_evidence = gather(evidence, source)
            proposal = self.clause(torch.cat((target_context, source_context, source_evidence, unit_slots), -1))
            messages = aggregate(proposal, ids, mask)
            relayed = source_evidence * (.85 + .15 * self.relay(proposal).sigmoid())
            evidence = torch.maximum(evidence, aggregate(relayed, ids, distinct, 'amax'))
            # Normalize message scale without discarding the complementary register.
            features = torch.cat((messages.tanh(), h[:, complement], h, evidence), -1)
            h = self.update(features.flatten(0, 1), h.flatten(0, 1)).reshape_as(h)
        return torch.cat((h, evidence), -1)


class NeuroSATWorkspace(nn.Module):
    """A literal-clause recurrence with complement messages in the style of NeuroSAT."""

    def __init__(self, width=9):
        super().__init__()
        self.width = width
        self.literal_message = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.clause_message = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.clause_update = nn.GRUCell(width + 1, width)
        self.literal_update = nn.GRUCell(2 * width + 1, width)
        self.literal_initial = nn.Parameter(torch.randn(width) * .1)
        self.clause_initial = nn.Parameter(torch.randn(width) * .1)

    def forward(self, inc, steps):
        ids, mask, _ = inc
        unit = ((ids[..., 0] == ids[..., 1]) & mask)[..., None].float()
        unit_slots = unit[..., None].expand(-1, -1, 2, 1)
        support = aggregate(unit_slots, ids, mask, 'amax')
        literal = self.literal_initial.expand(len(ids), 2 * VARIABLES, -1)
        clause = self.clause_initial.expand(*ids.shape[:2], -1)
        complement = torch.arange(2 * VARIABLES, device=ids.device) ^ 1
        for _ in range(steps):
            from_literals = gather(self.literal_message(literal), ids).sum(-2)
            clause_inputs = torch.cat((from_literals, unit), -1)
            clause = self.clause_update(clause_inputs.flatten(0, 1), clause.flatten(0, 1)).reshape_as(clause)
            outgoing = self.clause_message(clause)[..., None, :].expand(-1, -1, 2, -1)
            incoming = aggregate(outgoing, ids, mask)
            literal_inputs = torch.cat((incoming, literal[:, complement], support), -1)
            literal = self.literal_update(literal_inputs.flatten(0, 1), literal.flatten(0, 1)).reshape_as(literal)
        return torch.cat((literal, support), -1)


class Reasoner(nn.Module):
    def __init__(self, kind='variable', support_readout=False):
        super().__init__()
        if kind == 'variable':
            self.workspace = VariableWorkspace()
        elif kind == 'neurosat':
            self.workspace = NeuroSATWorkspace()
        else:
            raise ValueError(f'Unknown backbone {kind}')
        width = self.workspace.width + 1
        self.reader = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 3))
        self.support_reader = (nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 3))
                               if support_readout else None)

    def query_context(self, state, query):
        return torch.cat((gather(state, query), gather(state, query ^ 1)), -1)

    def read(self, state, query):
        logits = self.reader(self.query_context(state, query))
        if self.support_reader is None:
            return logits
        support = torch.cat((gather(state[..., -1:], query), gather(state[..., -1:], query ^ 1)), -1)
        return self.support_reader(support) + .1 * logits.tanh()

    def forward(self, premises, queries, steps):
        inc = parse(premises, queries)
        state = self.workspace(inc, steps)
        return self.read(state, inc.query)
