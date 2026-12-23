"""Shared neural world model and matched Stage 1 backbones."""
from dataclasses import dataclass

import torch
from torch import nn


WIDTH = 384
SLOTS = 24
FEATURES = 64
ARMS = ("full", "no_revision", "observation_only", "transformer", "looped", "gru")
DOMAINS = ("ada", "clrs", "minigrid")


def feedforward(width):
    return nn.Sequential(nn.Linear(WIDTH, width), nn.GELU(), nn.Linear(width, WIDTH))


class AttentionBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm_attn = nn.LayerNorm(WIDTH)
        self.norm_mlp = nn.LayerNorm(WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH, 8, batch_first=True)
        self.mlp = feedforward(hidden)

    def forward(self, x, visible):
        n = self.norm_attn(x)
        x = x + self.attn(n, n, n, key_padding_mask=~visible, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class GRUBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_recurrent = nn.LayerNorm(WIDTH)
        self.norm_mlp = nn.LayerNorm(WIDTH)
        self.recurrent = nn.GRU(WIDTH, WIDTH // 2, bidirectional=True, batch_first=True)
        self.mlp = feedforward(1696)

    def forward(self, x, visible):
        # Callers bucket packets by length. Packed sequences prevent a padded
        # suffix from entering the backward GRU in variable-length batches.
        n = self.norm_recurrent(x)
        if visible is not None:
            lengths = visible.sum(-1).to(device="cpu")
            packed = nn.utils.rnn.pack_padded_sequence(n, lengths, batch_first=True, enforce_sorted=False)
            hidden = self.recurrent(packed)[0]
            hidden = nn.utils.rnn.pad_packed_sequence(hidden, batch_first=True, total_length=x.shape[1])[0]
        else:
            hidden = self.recurrent(n)[0]
        x = x + hidden
        return x + self.mlp(self.norm_mlp(x))


@dataclass(frozen=True)
class Event:
    payload: torch.Tensor
    schema: torch.Tensor
    forecast_target: torch.Tensor
    visible: torch.Tensor
    target_mask: torch.Tensor
    byte_ids: torch.Tensor = None


@dataclass(frozen=True)
class Output:
    state: torch.Tensor
    contextual: torch.Tensor
    forecast: torch.Tensor
    revision: torch.Tensor


class SharedCore(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.slots = nn.Parameter(torch.empty(SLOTS, WIDTH))
        nn.init.normal_(self.slots, std=.02)
        self.forecast_attention = nn.MultiheadAttention(WIDTH, 8, batch_first=True)
        self.forecast_mlp = feedforward(768)
        self.forecast_norm = nn.LayerNorm(WIDTH)
        self.final_norm = nn.LayerNorm(WIDTH)
        self.adapters = nn.ModuleDict({name: nn.Linear(FEATURES, WIDTH) for name in DOMAINS})
        self.queries = nn.Linear(WIDTH, WIDTH)
        self.candidates = nn.Linear(WIDTH, WIDTH)
        self.scalars = nn.Linear(WIDTH, 4)
        if arm in ARMS[:3]:
            self.blocks = nn.ModuleList(AttentionBlock(1536) for _ in range(3))
            self.innovation = nn.Linear(WIDTH, WIDTH)
            self.gate = nn.Linear(3 * WIDTH, WIDTH)
        elif arm == "gru":
            self.blocks = nn.ModuleList(GRUBlock() for _ in range(3))
        else:
            self.blocks = nn.ModuleList(AttentionBlock(1792) for _ in range(3))

    def initial(self, batch):
        return self.slots.unsqueeze(0).expand(batch, -1, -1)

    def forward(self, event, domain, state=None, previous_action=None, *, adapter=None,
                suppress_residual=False, state_disabled=False, unpadded=False):
        if suppress_residual and self.arm != "full":
            raise ValueError("Residual suppression is an inference intervention on full Sakshi")
        encoder = self.adapters[domain] if adapter is None else adapter
        x = encoder(event.payload)
        if event.byte_ids is not None:
            x = x + adapter.bytes(event.byte_ids)
        q = encoder(event.schema)
        batch = x.shape[0]
        state = self.initial(batch) if state is None or state_disabled else state
        action = torch.zeros_like(state[:, :1]) if previous_action is None else encoder(previous_action)
        history = torch.cat((state, action), dim=1)
        estimate = self.forecast_attention(q, history, history, need_weights=False)[0]
        estimate = self.forecast_norm(q + self.forecast_mlp(estimate))
        mask = torch.cat((event.visible.new_ones((batch, SLOTS)), event.visible), dim=1)

        if self.arm in ARMS[:3]:
            target = event.forecast_target.to(dtype=estimate.dtype)
            innovation = target - estimate
            if self.arm == "observation_only":
                innovation = target
            elif self.arm == "no_revision":
                innovation = x
            elif suppress_residual:
                innovation = torch.zeros_like(innovation)
            admissible = event.target_mask.unsqueeze(-1)
            u = self.innovation(innovation * admissible) * admissible
            h = self.blocks[0](torch.cat((state, x + u), 1), mask)
            h = self.blocks[1](h, mask)
            candidate, events = h[:, :SLOTS], h[:, SLOTS:]
            pooled = (u.sum(1, keepdim=True) / admissible.sum(1, keepdim=True).clamp_min(1)).expand_as(state)
            gate = self.gate(torch.cat((state, candidate, pooled), -1)).sigmoid()
            read_state = state + gate * (candidate - state)
            written = candidate if self.arm == "no_revision" else read_state
            contextual = torch.cat((read_state, events), 1)
            for _ in range(3):
                contextual = self.blocks[2](contextual, mask)
        else:
            contextual = torch.cat((state, x), 1)
            order = (0, 1, 1, 1, 2) if self.arm == "looped" else (0, 1, 2)
            for index in order:
                valid = None if self.arm == "gru" and unpadded else mask
                contextual = self.blocks[index](contextual, valid)
            written = contextual[:, :SLOTS]
        return Output(written, self.final_norm(contextual), estimate, written - state)

    def score(self, output, query_indices, candidate_indices):
        q = output.contextual[:, query_indices]
        c = output.contextual[:, candidate_indices]
        return (self.queries(q) @ self.candidates(c).transpose(-1, -2)) * WIDTH ** -.5, self.scalars(q)


class TextAdapter(nn.Linear):
    def __init__(self):
        super().__init__(FEATURES, WIDTH)
        self.bytes = nn.Embedding(260, WIDTH)


class S12Adapter(nn.Linear):
    def __init__(self):
        super().__init__(FEATURES, WIDTH)
        self.assent = nn.Linear(WIDTH, 1)


def residual_effect(reference, intervention, original_logits, intervened_logits):
    """Unaggregated paired effects for the same pre-intervention state and inputs."""
    left = original_logits.float().softmax(-1)
    right = intervened_logits.float().softmax(-1)
    return {
        "state_l2": (reference.state - intervention.state).float().flatten(1).norm(dim=-1),
        "revision_l2": reference.revision.float().flatten(1).norm(dim=-1),
        "action_total_variation": .5 * (left - right).abs().sum(-1),
        "decision_changed": left.argmax(-1) != right.argmax(-1),
    }
