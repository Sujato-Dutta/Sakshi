"""Four- and eight-role evidence transport with observable counterfactual labels."""
from itertools import pairwise

import numpy as np
import torch


MAX_ROLES = 8
WRITE = 2
SWAP = WRITE + 2 * MAX_ROLES
QUERY = SWAP + MAX_ROLES - 1
VOCAB = QUERY + MAX_ROLES


def adjacent_role_bank(width: int, roles: int) -> torch.Tensor:
    if roles not in (4, 8) or width % roles:
        raise ValueError("Use four or eight equally sized role blocks")
    blocks = torch.arange(width).reshape(roles, -1)
    banks = [blocks.flatten()]
    for left, right in pairwise(range(roles)):
        route = blocks.clone()
        route[[left, right]] = blocks[[right, left]]
        banks.append(route.flatten())
    return torch.stack(banks)


def _replay(tokens, ticks, roles, transport="both"):
    memory = [0] * roles
    votes = [(-1, 0)] * roles
    answers = []
    for token, elapsed in zip(tokens, ticks, strict=True):
        if WRITE <= token < SWAP:
            role, value = divmod(token - WRITE, 2)
            previous, duration = votes[role]
            total = elapsed + (duration if previous == value else 0)
            if total >= 8:
                memory[role] = value
                votes[role] = (-1, 0)
            else:
                votes[role] = (value, total)
        elif SWAP <= token < QUERY:
            left = token - SWAP
            right = left + 1
            if transport != "none":
                memory[left], memory[right] = memory[right], memory[left]
            if transport == "both":
                votes[left], votes[right] = votes[right], votes[left]
        elif token >= QUERY:
            answers.append(memory[token - QUERY])
    return answers


def sample_role_transport(rng, batch, roles, *, queries=4, gap=2, swaps=2):
    """Emit queries in the episode without including any previous answers in the input."""
    examples = []
    for _ in range(batch):
        tokens, ticks = [], []

        def emit(token, elapsed=1):
            tokens.append(token)
            ticks.append(elapsed)

        def distract():
            for _ in range(int(rng.integers(0, gap + 1))):
                emit(1, int(rng.integers(1, 9)))

        for role in rng.permutation(roles):
            value = int(rng.integers(2))
            emit(WRITE + 2 * role + value, 8)
        for _ in range(queries):
            role = int(rng.integers(roles))
            value = int(rng.integers(2))
            emit(WRITE + 2 * role + value, 5)
            for _ in range(swaps):
                distract()
                # Prefer an edge touching the unfinished write. All edges also occur as distractors.
                if rng.random() < .8:
                    left = min(role, roles - 2) if role == 0 or rng.random() < .5 else role - 1
                else:
                    left = int(rng.integers(roles - 1))
                emit(SWAP + left)
                if role in (left, left + 1):
                    role = 2 * left + 1 - role
            distract()
            addressed = role if rng.random() < .75 else int(rng.integers(roles))
            emit(WRITE + 2 * addressed + value, int(rng.integers(2, 5)))
            emit(QUERY + addressed)
        answers = _replay(tokens, ticks, roles)
        none = _replay(tokens, ticks, roles, "none")
        committed_only = _replay(tokens, ticks, roles, "commitment")
        episodes = (tokens, ticks, [i for i, token in enumerate(tokens) if token >= QUERY], answers,
                    [a != b for a, b in zip(answers, none)], [a != b for a, b in zip(answers, committed_only)])
        examples.append(episodes)

    length = max(len(example[0]) for example in examples)
    x = torch.zeros(batch, length, dtype=torch.long)
    dt = torch.zeros(batch, length, 1)
    for row, (tokens, ticks, *_) in enumerate(examples):
        x[row, :len(tokens)] = torch.tensor(tokens)
        dt[row, :len(ticks), 0] = torch.tensor(ticks) / 4.
    fields = tuple(torch.tensor(items) for items in zip(*(example[2:] for example in examples)))
    route = torch.where((x >= SWAP) & (x < QUERY), x - SWAP + 1, 0)
    return x, dt, *fields, route
