"""Task-specific interfaces around shared equivariant reasoning processors."""

import math

import torch
from torch import nn

from .p6a_data import EDGE_WIDTH, FAMILIES, NODE_WIDTH


ARMS = ('unary', 'gnn', 'looped', 'edge_transformer', 'continuous', 'phase')
WIDTHS = {'unary': 18, 'gnn': 17, 'looped': 18, 'edge_transformer': 16, 'continuous': 16, 'phase': 16}
PAIR = ('edge_transformer', 'continuous', 'phase')
DT, BETA = .65, .9


def mean_pool(values, mask, axis):
    return (values * mask[..., None]).sum(axis) / mask.sum(axis).clamp_min(1)[..., None]


def cubic_flow(values, alpha):
    """Exact field step for dm/dt = alpha m - beta m^3, with alpha frozen."""
    x = 2 * DT * alpha
    small = x.abs() < 1e-4
    ratio = torch.where(small, 1 + x / 2 + x.square() / 6, torch.expm1(x) / torch.where(small, 1., x))
    scale = (1 + 2 * BETA * DT * ratio * values.square()).rsqrt()
    return values * torch.exp(DT * alpha) * scale


class Interface(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.node = nn.Linear(NODE_WIDTH, width)
        self.edge = nn.Linear(EDGE_WIDTH, width)
        self.head = nn.Sequential(nn.Linear(3 * width + 1, width), nn.SiLU(), nn.Linear(width, 3))

    def encode(self, batch):
        return self.node(batch.node).tanh(), self.edge(batch.edge).tanh()

    def read(self, features, context):
        return self.head(torch.cat((*features, context), -1))


class PairProcessor(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.left = nn.Linear(width, width)
        self.right = nn.Linear(width, width)
        if arm == 'edge_transformer':
            self.query = nn.Linear(width, width)
            self.key = nn.Linear(width, width)
        self.recur = nn.GRUCell(3 * width, width)
        self.rate = nn.Linear(width, width)

    def forward(self, state, raw, mask, field=None):
        pair_mask = mask[:, :, None] & mask[:, None, :]
        left = self.left(state).tanh() * pair_mask[..., None]
        right = self.right(state).tanh() * pair_mask[..., None]
        if self.arm == 'edge_transformer':
            score = torch.einsum('bikd,bkjd->bijk', self.query(state), self.key(state)) / math.sqrt(state.shape[-1])
            weights = score.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
            composition = torch.einsum('bijk,bikd,bkjd->bijd', weights, left, right)
        else:
            # One matrix multiply per channel shares the sum over mediators.
            composition = (left.permute(0, 3, 1, 2) @ right.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            composition = composition / mask.sum(-1).clamp_min(1)[:, None, None, None]
        incoming = torch.cat((raw, state.transpose(1, 2), composition), -1)
        updated = self.recur(incoming.flatten(0, 2), state.flatten(0, 2)).reshape_as(state)
        alpha = .65 * self.rate(updated).tanh()
        use_phase = self.arm == 'phase' if field is None else field == 'phase'
        flowed = cubic_flow(updated, alpha) if use_phase else updated * torch.exp(-DT * alpha.abs())
        return flowed * pair_mask[..., None], alpha


class UnaryProcessor(nn.Module):
    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        if arm == 'looped':
            self.attention = nn.MultiheadAttention(width, 3, dropout=0., batch_first=True)
            self.bias = nn.Linear(width, 3)
            self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            self.norm1 = nn.LayerNorm(width)
            self.norm2 = nn.LayerNorm(width)
        else:
            self.recur = nn.GRUCell(2 * width, width)
            self.message = (nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
                            if arm == 'gnn' else nn.Linear(width, width))

    def forward(self, state, raw, edges, adjacency, mask):
        if self.arm == 'looped':
            bias = self.bias(edges).permute(0, 3, 1, 2)
            bias = bias.masked_fill(~mask[:, None, None, :], -torch.inf).flatten(0, 1)
            normalized = self.norm1(state)
            context, _ = self.attention(normalized, normalized, normalized, attn_mask=bias, need_weights=False)
            state = state + context
            return (state + self.ff(self.norm2(state))) * mask[..., None]
        if self.arm == 'gnn':
            nodes, n = state.shape[:2]
            pair = torch.cat((state[:, :, None].expand(nodes, n, n, -1), state[:, None].expand(nodes, n, n, -1), edges), -1)
            context = mean_pool(self.message(pair), adjacency, 2)
        else:
            weights = adjacency.to(state.dtype) / adjacency.sum(-1, keepdim=True).clamp_min(1)
            context = weights @ self.message(state)
        incoming = torch.cat((raw, context), -1)
        return self.recur(incoming.flatten(0, 1), state.flatten(0, 1)).reshape_as(state) * mask[..., None]


class RelationalReasoner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        width = WIDTHS[arm]
        self.interfaces = nn.ModuleDict({family: Interface(width) for family in FAMILIES})
        self.processor = PairProcessor(width, arm) if arm in PAIR else UnaryProcessor(width, arm)

    def forward(self, batch, family, rounds, *, field=None, diagnose=False):
        interface = self.interfaces[family]
        node, edges = interface.encode(batch)
        mask, query = batch.mask, batch.query
        index = torch.arange(len(node), device=node.device)
        source, target = query.unbind(-1)
        predictions, rates = [], []
        adjacency = batch.edge[..., :8].abs().any(-1) & mask[:, :, None] & mask[:, None, :]
        if self.arm in PAIR:
            raw = (edges + node[:, :, None] + node[:, None]).tanh()
            state = raw * (mask[:, :, None] & mask[:, None, :])[..., None]
        else:
            raw = node + mean_pool(edges, adjacency, 2)
            state = raw * mask[..., None]
        for _ in range(rounds):
            if self.arm in PAIR:
                state, alpha = self.processor(state, raw, mask, field)
                features = (state[index, source, target], mean_pool(state[index, source, :], mask, 1),
                            mean_pool(state[index, :, target], mask, 1))
                if diagnose:
                    valid = (mask[:, :, None] & mask[:, None, :])[..., None]
                    rates.append(float(((alpha > 0) & valid).sum() / (valid.sum() * alpha.shape[-1])))
            else:
                state = self.processor(state, raw, edges, adjacency, mask)
                features = (state[index, source], state[index, target], mean_pool(state, mask, 1))
            predictions.append(interface.read(features, batch.context))
        return torch.stack(predictions, 1), rates
