"""Belief-revision tasks with event labels and a separate token-level oracle."""
from __future__ import annotations

from itertools import groupby
from math import fsum
from typing import NamedTuple

import numpy as np
import torch


ROLES = 6
PAD, GAP, OBS = 0, 1, 2
QUERY = OBS + 2 * ROLES
OPEN = QUERY + ROLES
VOCAB = OPEN + ROLES
CRITERION = 4.5
SPLITS = ("clock_coarse", "clock_fine", "selective_overwrite", "misinformation_correction",
          "retention_pressure", "delayed_reversals")
PRESSURE_SPLIT = "clock_interleaved"


class Episodes(NamedTuple):
    tokens: torch.Tensor
    delta: torch.Tensor
    labels: torch.Tensor
    revision: torch.Tensor
    retention: torch.Tensor


def symbolic_revision(tokens, delta):
    """Parse maximal observation runs and replay confirmed writes from the raw tape."""
    beliefs = {}
    answers = {}
    stream = enumerate(zip(tokens, delta, strict=True))
    for token, run in groupby(stream, key=lambda item: item[1][0]):
        if OBS <= token < QUERY:
            association, proposition = divmod(token - OBS, 2)
            if fsum(duration for _, (_, duration) in run) >= CRITERION:
                beliefs[association] = proposition
        elif QUERY <= token < OPEN:
            for index, _ in run:
                answers[index] = beliefs[token - QUERY]
        elif token not in (PAD, GAP) and not OPEN <= token < VOCAB:
            raise ValueError(f"Unrecognized token {token}")
    return answers


def symbolic_legacy(tokens, delta, query_index):
    """Independently parse the legacy P2-B rumor tape before its answer suffix."""
    from .tasks import ANS_0, DIST0, QUERY as LEGACY_QUERY, ROLE_0, VAL_0

    beliefs = {}
    role, value, duration = None, None, []

    def store():
        if role is not None and value is not None and fsum(duration) >= CRITERION:
            beliefs[role] = value

    for token, elapsed in zip(tokens[:query_index], delta[:query_index], strict=True):
        if token in (VAL_0, VAL_0 + 1):
            if role is None or (value is not None and value != token - VAL_0):
                raise ValueError("Malformed observation packet")
            value = token - VAL_0
            duration.append(elapsed)
            continue
        store()
        value, duration = None, []
        if ROLE_0 <= token < ROLE_0 + 2:
            role = token - ROLE_0
        elif DIST0 <= token < DIST0 + 4:
            role = None
        elif token != LEGACY_QUERY:
            raise ValueError(f"Malformed legacy token {token}")
    if tokens[query_index - 1] != LEGACY_QUERY:
        raise ValueError("Missing query marker")
    return ANS_0 + beliefs[tokens[query_index] - ROLE_0]


class Episode:
    def __init__(self):
        self.tokens = []
        self.delta = []
        self.belief = {}
        self.initialized = set()
        self.changed = set()
        self.probed = set()
        self.queries = {}

    def gap(self, count):
        self.tokens.extend([GAP] * count)
        self.delta.extend([1.] * count)

    def packet(self, role, bit, length, reliable, rng):
        # Only the generated semantic flag updates this label ledger.
        total = rng.uniform(5.6, 6.5) if reliable else rng.uniform(2.5, 3.4)
        mix = rng.uniform(.94, 1.06, size=length)
        self.gap(1)
        self.tokens.append(OPEN + role)
        self.delta.append(1.)
        self.tokens.extend([OBS + 2 * role + bit] * length)
        self.delta.extend((total * mix / mix.sum()).tolist())
        if reliable:
            if role in self.initialized:
                self.changed.add(role)
            self.initialized.add(role)
            self.belief[role] = bit

    def ask(self, roles, *, revision=False, final=False):
        for role in roles:
            if revision:
                self.probed.add(role)
            target = role in self.changed or role in self.probed
            self.queries[len(self.tokens)] = (self.belief[role], revision or (final and target), final and not target)
            self.tokens.append(QUERY + role)
            self.delta.append(1.)


def _episode(seed, split, reliable=None):
    rng = np.random.default_rng(seed)
    episode = Episode()
    roles = rng.permutation(ROLES).tolist()
    bits = rng.integers(0, 2, size=ROLES).tolist()
    for role in roles:
        episode.packet(role, bits[role], int(rng.integers(4, 7)), True, rng)
    target, second = roles[:2]
    episode.gap(int(rng.integers(1, 7)))
    if split in ("clock_coarse", "clock_fine"):
        n = 2 if split == "clock_coarse" else 10
        episode.packet(target, 1 - bits[target], n, reliable, rng)
        episode.ask([target], revision=True)
    elif split == PRESSURE_SPLIT:
        # The final packet's duration is the only difference between twins.
        # Short misinformation repeats at several addresses before the target decision.
        for _ in range(int(rng.integers(3, 6))):
            for role in rng.permutation(roles[:4]):
                episode.packet(int(role), 1 - bits[role], int(rng.choice([2, 5, 10])), False, rng)
            episode.gap(int(rng.integers(4, 14)))
        episode.packet(target, 1 - bits[target], int(rng.choice([2, 10])), reliable, rng)
        episode.ask([target], revision=True)
    elif split == "selective_overwrite":
        for role in (target, second):
            episode.packet(role, 1 - bits[role], 5, True, rng)
    elif split == "misinformation_correction":
        episode.packet(target, 1 - bits[target], 5, False, rng)
        episode.ask([target], revision=True)
        episode.packet(target, bits[target], 5, True, rng)
        episode.ask([target], revision=True)
    elif split == "retention_pressure":
        episode.packet(target, 1 - bits[target], 5, True, rng)
        for role in roles[1:]:
            for _ in range(3):
                episode.packet(role, 1 - bits[role], 4, False, rng)
    elif split == "delayed_reversals":
        for _ in range(4):
            episode.gap(int(rng.integers(75, 121)))
            episode.packet(target, 1 - episode.belief[target], 4, True, rng)
            episode.ask([target], revision=True)
    elif split in ("train", "train_pressure"):
        for _ in range(int(rng.integers(2, 6))):
            role = int(rng.integers(ROLES))
            if split == "train_pressure" and rng.random() < .55:
                for _ in range(int(rng.integers(1, 3))):
                    episode.packet(role, 1 - episode.belief[role], int(rng.integers(4, 7)), False, rng)
                episode.ask([role], revision=True)
            episode.packet(role, 1 - episode.belief[role], int(rng.integers(4, 7)),
                           bool(rng.integers(2)), rng)
            if rng.random() < .5:
                episode.ask([role], revision=True)
            episode.gap(int(rng.integers(1, 9)))
    else:
        raise ValueError(split)
    # Always query all associations in an order independent of which one was updated.
    episode.ask(rng.permutation(ROLES).tolist(), final=True)
    return episode


def sample_revision(rng, count, split="train", *, audit=False):
    matched_clocks = split.startswith("clock_")
    if count < 1 or (matched_clocks and count % 2):
        raise ValueError("Clock splits require complete pairs")
    episodes = []
    for seed in rng.integers(1 << 62, size=count // (2 if matched_clocks else 1)):
        if matched_clocks:
            episodes.extend([_episode(seed, split, False), _episode(seed, split, True)])
        else:
            episodes.append(_episode(seed, split))
    shape = (count, max(len(episode.tokens) for episode in episodes))
    tokens = torch.full(shape, PAD, dtype=torch.long)
    delta = torch.zeros(shape, dtype=torch.float32)
    labels = torch.full(shape, -1, dtype=torch.long)
    revision = torch.zeros(shape, dtype=torch.bool)
    retention = torch.zeros(shape, dtype=torch.bool)
    for row, episode in enumerate(episodes):
        end = len(episode.tokens)
        tokens[row, :end] = torch.tensor(episode.tokens)
        delta[row, :end] = torch.tensor(episode.delta)
        if audit:
            observed = symbolic_revision(tokens[row].tolist(), delta[row].tolist())
            expected = {index: record[0] for index, record in episode.queries.items()}
            if observed != expected:
                raise AssertionError(f"Symbolic label mismatch in {split} at row {row}")
        for index, (bit, was_revision, was_retention) in episode.queries.items():
            labels[row, index] = bit
            revision[row, index] = was_revision
            retention[row, index] = was_retention
    return Episodes(tokens, delta.unsqueeze(-1), labels, revision, retention)
