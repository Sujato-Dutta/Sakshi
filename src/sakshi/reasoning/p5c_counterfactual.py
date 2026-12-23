"""Temporary support initialization for the frozen P5-B recurrence."""

import torch
from torch import nn
from torch.nn import functional as F

from .boolean import VARIABLES
from .p5b_backbone import VariableWorkspace, aggregate, gather
from .p5b_data import Incidence, parse


def fork(inc, both=True):
    guesses = torch.stack((inc.query, inc.query ^ 1), -1) if both else inc.query[..., None]
    repeats = guesses.shape[1] * guesses.shape[2]
    return Incidence(inc.literals.repeat_interleave(repeats, 0), inc.mask.repeat_interleave(repeats, 0),
                     guesses.flatten()), guesses.shape


def propagate(workspace, inc, rounds, *, premise_units=False):
    """Use the P5-B learned layers with the support register initialized by an assumption.

    With no assumption and premise_units=True this is the P5-B forward recurrence.
    The sole-assumption clock treats unit clauses as ordinary implication edges.
    """
    ids, mask, assumed = inc
    unit = (ids[..., 0] == ids[..., 1]) & mask
    unit_slots = unit[..., None, None].expand(-1, -1, 2, 1).float()
    strength = workspace.seed_strength.sigmoid()
    support = aggregate(unit_slots, ids, mask, 'amax') * strength if premise_units else strength.new_zeros(
        len(ids), 2 * VARIABLES, 1)
    if assumed is not None:
        temporary = F.one_hot(assumed, 2 * VARIABLES).unsqueeze(-1) * strength
        support = torch.maximum(support, temporary)
    hidden = support.new_zeros(len(ids), 2 * VARIABLES, workspace.width)
    complement = torch.arange(2 * VARIABLES, device=ids.device) ^ 1
    sources = ids.flip(-1) ^ 1
    edge_mask = mask & ~unit if premise_units else mask
    history = [torch.cat((hidden, support), -1)]
    for _ in range(rounds):
        incoming = gather(support, sources)
        proposal = workspace.clause(torch.cat((gather(hidden, ids), gather(hidden, sources), incoming, unit_slots), -1))
        messages = aggregate(proposal, ids, mask).tanh()
        relayed = incoming * (.85 + .15 * workspace.relay(proposal).sigmoid())
        support = torch.maximum(support, aggregate(relayed, ids, edge_mask, 'amax'))
        features = torch.cat((messages, hidden[:, complement], hidden, support), -1)
        hidden = workspace.update(features.flatten(0, 1), hidden.flatten(0, 1)).reshape_as(hidden)
        history.append(torch.cat((hidden, support), -1))
    return torch.stack(history, dim=1)


def classify_conflicts(conflicts):
    """Three-class truth table over two predicted branch conflict probabilities."""
    positive, negative = conflicts.unbind(-1)
    return torch.stack((F.logsigmoid(-positive) + F.logsigmoid(negative),
                        F.logsigmoid(positive) + F.logsigmoid(-negative),
                        F.logsigmoid(-positive) + F.logsigmoid(-negative)), -1)


class Counterfactual(nn.Module):
    def __init__(self, workspace=None, single=False):
        super().__init__()
        self.workspace = VariableWorkspace() if workspace is None else workspace
        self.single = single
        width = self.workspace.width + 1
        self.local = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, 1))
        if self.single:
            self.reader = nn.Sequential(nn.Linear(2 * width + 1, 6), nn.SiLU(), nn.Linear(6, 3))

    def forward(self, premises, queries, rounds):
        incidence, shape = fork(parse(premises, queries), both=not self.single)
        trace = propagate(self.workspace, incidence, rounds)
        pair = trace.unflatten(-2, (VARIABLES, 2))
        left, right = pair.unbind(-2)
        # Symmetric features leave names and the ordering of signs out of the conflict detector.
        local = self.local(torch.cat((torch.minimum(left, right), torch.maximum(left, right)), -1)).squeeze(-1)
        branch = local.amax(-1).reshape(*shape, -1).transpose(-1, -2)
        if self.single:
            final = trace[:, -1]
            context = torch.cat((gather(final, incidence.query[:, None]).squeeze(1),
                                 gather(final, (incidence.query ^ 1)[:, None]).squeeze(1),
                                 branch[..., -1, 0].reshape(-1, 1)), -1)
            prediction = self.reader(context).reshape(*shape[:2], 3)
        else:
            prediction = classify_conflicts(branch[..., -1, :])
        return prediction, branch, local.reshape(*shape, rounds + 1, VARIABLES)
