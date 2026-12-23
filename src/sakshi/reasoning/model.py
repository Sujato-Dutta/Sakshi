"""Raw-token reasoners with a common three-class and two-world readout."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import jvp

from .boolean import PAD, VARIABLES, VOCABULARY
from .routing import normalize, phase_amplitude, solve_route


ARMS = ('phase', 'fixed', 'gradient', 'random', 'entropy', 'single', 'transformer', 'looped')


@dataclass(frozen=True)
class RoutingConfig:
    epsilon: float = .01
    gamma: float = 1.6
    beta: float = 4.
    steps: int = 4
    fixed_amplitude: float = .20
    split_rate: float = .5


class Tokens(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Embedding(VOCABULARY, width // 2, padding_idx=PAD)
        self.clause = nn.Linear(5 * (width // 2), width)
        self.query = nn.Linear(width, width)

    def forward(self, premises, queries):
        clause = self.clause(self.embedding(premises).flatten(-2)).tanh()
        query = self.query(self.embedding(queries).flatten(-2)).tanh()
        return clause, query, premises[..., 0] != PAD


class Output(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(2 * width + 1, width), nn.Tanh())
        self.classes = nn.Linear(width, 3)
        self.worlds = nn.Linear(width, 2 * VARIABLES)
        self.weight = nn.Linear(width, 1, bias=False)

    def forward(self, state, query, score):
        hidden = self.features(torch.cat((state, query, score), dim=-1))
        return self.classes(hidden), self.worlds(hidden).unflatten(-1, (2, VARIABLES)), self.weight(hidden)


class Workspace(nn.Module):
    def __init__(self, arm, width=32, residual_width=8, prefix=3):
        super().__init__()
        self.arm, self.width, self.prefix = arm, width, prefix
        self.tokens = Tokens(width)
        self.constraints = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, residual_width))
        self.residual_scale = math.sqrt(residual_width)
        self.key = nn.Linear(width, width, bias=False)
        self.read_query = nn.Linear(2 * width, width, bias=False)
        self.update = nn.GRUCell(3 * width + residual_width, width)
        self.query_direction = nn.Linear(width, width)
        self.output = Output(width)

    def residual(self, state, premise_summary):
        return self.constraints(torch.cat((state, premise_summary), dim=-1)).tanh() / self.residual_scale

    def step(self, state, query, summary, clauses, keys, mask):
        look = self.read_query(torch.cat((state, query), dim=-1))
        logits = (keys * look[:, None]).sum(-1) / math.sqrt(self.width)
        weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(-1)
        read = (weights[..., None] * clauses).sum(1)
        inputs = torch.cat((query, summary, read, self.residual(state, summary)), -1)
        return self.update(inputs, state)

    def forward(self, premises, queries, *, routing=RoutingConfig(), updates=6, memory_context=None,
                random_values=None, diagnostics=False):
        """Optional frozen context is premise-level [batch, width] and external to the reasoner."""
        if updates < 2 or updates % 2:
            raise ValueError("Use an even refinement budget >= 2")
        clauses, query, mask = self.tokens(premises, queries)
        summary = (clauses * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[..., None]
        if memory_context is not None:
            if memory_context.shape != summary.shape:
                raise ValueError("Memory context must match the premise workspace shape")
            summary = summary + memory_context.detach()
        keys = self.key(clauses)
        state = torch.zeros_like(summary)
        neutral = torch.zeros_like(summary)
        for _ in range(self.prefix):
            state = self.step(state, neutral, summary, clauses, keys, mask)

        batch, queries_per_premise, _ = query.shape
        premise_index = torch.arange(batch, device=state.device).repeat_interleave(queries_per_premise)
        state = state[premise_index]
        query = query.flatten(0, 1)
        summary, clauses, keys, mask = (x[premise_index] for x in (summary, clauses, keys, mask))
        raw_gradient = self.query_direction(query).tanh() / math.sqrt(self.width)
        g, valid = normalize(raw_gradient.detach())
        score = lambda z, grad: (z * grad).sum(-1, keepdim=True)
        route_residual = lambda z: self.residual(z, summary.detach())
        opened = torch.zeros_like(valid)
        offset = torch.zeros_like(state)
        details = {}
        if self.arm in ('phase', 'fixed'):
            route = solve_route(route_residual, state.detach(), g, epsilon=routing.epsilon,
                                gamma=routing.gamma, steps=routing.steps)
            opened = route.open
            chi = (route.lower + route.upper - route.residual.square()) / 2
            amplitude = phase_amplitude(chi, routing.gamma, routing.beta)
            offset = route.direction * (amplitude if self.arm == 'phase' else routing.fixed_amplitude)
            if diagnostics:
                probe, _ = normalize(torch.cos(torch.arange(self.width, device=g.device).expand_as(g)))
                with torch.no_grad():
                    _, response = jvp(route_residual, (state.detach(),), (probe,))
                details.update(chi=chi.flatten(), lower=route.lower.flatten(), upper=route.upper.flatten(),
                               undecided=route.undecided.flatten(), solve_residual=route.residual.flatten(),
                               solver_iterations=route.iterations.flatten(),
                               probe_jacobian_norm=response.norm(dim=-1),
                               residual_norm=route_residual(state.detach()).detach().norm(dim=-1),
                               query_norm=raw_gradient.detach().norm(dim=-1),
                               amplitude=amplitude.flatten())
        elif self.arm in ('gradient', 'random', 'entropy'):
            if random_values is None:
                raise ValueError("Direction controls require paired random variates")
            gate_uniform, random_direction = random_values
            if self.arm == 'entropy':
                with torch.no_grad():
                    logits, _, _ = self.output(state, query, score(state, raw_gradient))
                    p = logits.softmax(-1)
                    entropy = -(p * logits.log_softmax(-1)).sum(-1)
                    count = round(routing.split_rate * len(entropy))
                    selected = entropy.argsort(descending=True)[:count]
                    opened[selected] = True
            else:
                opened = gate_uniform.reshape_as(valid) < routing.split_rate
            direction = normalize(random_direction.reshape_as(state))[0] if self.arm == 'random' else g
            offset = routing.fixed_amplitude * direction
            opened = opened & valid

        split, closed = opened.flatten().nonzero().flatten(), (~opened.flatten()).nonzero().flatten()
        # Two half-length refinements spend the same total trajectory updates as one full-length path.
        merged = torch.cat((closed, split, split))
        signs = torch.cat((torch.zeros_like(closed), torch.ones_like(split), -torch.ones_like(split)))
        active = state[merged] + signs[:, None] * offset[merged]
        inputs = (query[merged], summary[merged], clauses[merged], keys[merged], mask[merged])
        for _ in range(updates // 2):
            active = self.step(active, *inputs)
        continuation = active[:len(closed)]
        if len(closed):
            inputs = (query[closed], summary[closed], clauses[closed], keys[closed], mask[closed])
            for _ in range(updates // 2):
                continuation = self.step(continuation, *inputs)
        active = torch.cat((continuation, active[len(closed):]))
        scores = score(active, raw_gradient[merged])
        logits, worlds, weight = self.output(active, query[merged], scores)
        start = len(closed)
        stop = start + len(split)
        pair_weights = torch.stack((weight[start:stop], weight[stop:]), dim=1).softmax(1)
        combined = (pair_weights * torch.stack((logits[start:stop], logits[stop:]), dim=1)).sum(1)
        pair_worlds = torch.stack((worlds[start:stop, 0], worlds[stop:, 0]), dim=1)
        order = torch.cat((closed, split)).argsort()
        logits = torch.cat((logits[:start], combined))[order]
        worlds = torch.cat((worlds[:start], pair_worlds))[order]
        details.update(open=opened.flatten(), zero_query=(~valid).flatten())
        return logits.reshape(batch, queries_per_premise, 3), worlds.reshape(batch, queries_per_premise, 2, VARIABLES), details


class Transformer(nn.Module):
    def __init__(self, arm, width, layers):
        super().__init__()
        self.arm = arm
        self.tokens = Tokens(width)
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.,
                                                               batch_first=True, norm_first=True)
                                    for _ in range(layers if arm == 'transformer' else 1))
        self.output = Output(width)
        self.norm = nn.LayerNorm(width)

    def forward(self, premises, queries, *, updates, **_):
        clauses, query, mask = self.tokens(premises, queries)
        batch, count, width = query.shape
        query = query.flatten(0, 1)
        seq = torch.cat((query[:, None], clauses.repeat_interleave(count, dim=0)), dim=1)
        padding = torch.cat((torch.zeros_like(mask[:, :1]), ~mask), dim=1).repeat_interleave(count, dim=0)
        layers = self.layers[:updates] if self.arm == 'transformer' else [self.layers[0]] * updates
        for layer in layers:
            seq = layer(seq, src_key_padding_mask=padding)
        logits, worlds, _ = self.output(self.norm(seq[:, 0]), query, query.new_zeros((len(query), 1)))
        return logits.reshape(batch, count, 3), worlds.reshape(batch, count, 2, VARIABLES), {}


def make_model(arm, depth=4):
    if arm == 'transformer':
        return Transformer(arm, width=20, layers=depth)
    if arm == 'looped':
        return Transformer(arm, width=40, layers=1)
    if arm in ARMS:
        return Workspace(arm)
    raise ValueError(f"Unknown reasoner {arm}")
