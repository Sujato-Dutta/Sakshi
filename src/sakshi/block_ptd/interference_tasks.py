"""Address-load and interference tasks with a separate raw-observation replay."""
from __future__ import annotations

from math import fsum
from typing import NamedTuple

import numpy as np
import torch


SLOTS, ENTITIES = 4, 12
PAD, START, OBSERVE, QUERY, GAP = range(5)
THRESHOLD = 4.5
TASK_LEVELS = {
    "erosion": (2, 6, 14),
    "conflict": (2, 5, 9),
    "saturation": (4, 8, 12),
    "reversal": (2, 5, 9),
    "partial": (1, 3, 5),
    "delay": (4, 12, 24),
}


class TrialBatch(NamedTuple):
    event: torch.Tensor
    address: torch.Tensor
    value: torch.Tensor
    clock: torch.Tensor
    answer: torch.Tensor
    revised: torch.Tensor
    protected: torch.Tensor


def symbolic_replay(events, addresses, values, clocks):
    """Commit a packet only after intersecting its visible address supports."""
    known, answers = {}, {}
    candidates, elapsed = set(), []
    bit = None

    def finish():
        if elapsed and len(candidates) != 1:
            raise ValueError("An observation packet does not identify one association")
        if fsum(elapsed) >= THRESHOLD:
            known[next(iter(candidates))] = bit

    for index, (event, address, value, dt) in enumerate(zip(events, addresses, values, clocks, strict=True)):
        support = {i for i, probability in enumerate(address) if probability > 0.}
        if event != OBSERVE:
            finish()
            candidates, elapsed, bit = support, [], None
        if event == OBSERVE:
            candidates.intersection_update(support)
            if bit is not None and bit != value:
                raise ValueError("Values disagree within a packet")
            bit = value
            elapsed.append(dt)
        elif event == QUERY:
            if len(support) != 1:
                raise ValueError("A query must identify one association")
            answers[index] = known[next(iter(support))]
    finish()
    return answers


class Trial:
    def __init__(self, rng):
        self.rng = rng
        self.tape = []
        self.known = {}
        self.questions = {}

    def emit(self, event, entities=(), value=0, dt=1.):
        address = [0.] * ENTITIES
        for entity in entities:
            address[entity] = 1. / len(entities)
        self.tape.append((event, address, value, dt))

    def packet(self, entity, value, reliable, *, pulses=None, decoy=None):
        if pulses is None:
            pulses = int(self.rng.integers(3, 6))
        length = self.rng.uniform(5.4, 6.4) if reliable else self.rng.uniform(2.5, 3.6)
        allocation = self.rng.uniform(.85, 1.15, size=pulses)
        observed = (entity,) if decoy is None else (entity, decoy)
        self.emit(START, observed)
        for tick, dt in enumerate(length * allocation / allocation.sum()):
            self.emit(OBSERVE, (entity,) if tick == pulses - 1 else observed, value, float(dt))
        if reliable:
            self.known[entity] = value

    def ask(self, entity, *, revised=False, protected=False):
        self.questions[len(self.tape)] = (self.known[entity], revised, protected)
        self.emit(QUERY, (entity,))


def _trial(seed, task, level, *, training, reliable=None, cadence=None):
    rng = np.random.default_rng(seed)
    tape = Trial(rng)
    base = rng.permutation(SLOTS).tolist()
    target, alternate = base[:2]
    alias = target + SLOTS
    values = rng.integers(2, size=ENTITIES).tolist()
    occupants = [entity + collision * SLOTS for collision in range(3) for entity in base]
    initial = base if task != "saturation" else occupants[:level]
    initial = rng.permutation(initial).tolist()
    for entity in initial:
        tape.packet(entity, values[entity], True)

    if task == "erosion":
        for _ in range(level):
            tape.packet(alias, int(rng.integers(2)), True)
        tape.ask(alias)
        tape.ask(target, protected=True)
    elif task == "conflict":
        for _ in range(level):
            tape.packet(target, 1 - values[target], False)
        if cadence is None:
            clock = int(rng.choice([3, 4, 5] if training else [2, 8]))
        else:
            clock = cadence
            # Keep the terminal packet duration paired across rumor loads and cadences.
            tape.rng = np.random.default_rng(np.random.SeedSequence([seed, 70983]))
        tape.packet(target, 1 - values[target], reliable, pulses=clock)
        tape.ask(target, revised=True)
    elif task == "saturation":
        updated = set()
        for _ in range(2):
            entity = int(rng.choice(initial))
            tape.packet(entity, 1 - tape.known[entity], True)
            tape.ask(entity, revised=True)
            updated.add(entity)
        for entity in rng.permutation(initial):
            tape.ask(int(entity), protected=entity not in updated)
    elif task == "reversal":
        for _ in range(level):
            tape.packet(target, 1 - tape.known[target], True)
            tape.packet(target, 1 - tape.known[target], False)
            tape.ask(target, revised=True)
    elif task == "partial":
        for _ in range(level):
            tape.packet(target, 1 - tape.known[target], True, decoy=alternate)
            tape.packet(alternate, 1 - values[alternate], False, decoy=target)
            tape.ask(target, revised=True)
        tape.ask(alternate, protected=True)
    elif task == "delay":
        for i in range(level):
            tape.emit(GAP, dt=float(rng.uniform(.5, 2.)))
            tape.packet(int(rng.choice([alias, alternate])), int(rng.integers(2)), True)
            if i % 4 == 3:
                tape.ask(target, protected=True)
        tape.ask(target, protected=True)
        tape.packet(target, 1 - tape.known[target], True)
        tape.ask(target, revised=True)
    else:
        raise ValueError(task)
    if task != "saturation":
        for entity in base:
            if entity != target and (task not in ("partial", "delay") or entity != alternate):
                tape.ask(entity, protected=True)
    return tape


def sample_interference(rng, count, task=None, level=None, *, audit=False, cadence=None):
    training = task is None
    paired = task == "conflict"
    if count < 1 or (paired and count % 2) or (cadence is not None and (not paired or cadence < 1)):
        raise ValueError("Conflicting-evidence trials need complete pairs")
    tapes = []
    for seed in rng.integers(1 << 60, size=count // (2 if paired else 1)):
        name, load = task, level
        if training:
            name = str(rng.choice(tuple(TASK_LEVELS)))
            load = int(rng.choice([4, 6, 8] if name == "saturation" else [1, 2, 3]))
        reliability = (False, True) if paired else (bool(rng.integers(2)),)
        for reliable in reliability:
            tapes.append(_trial(seed, name, load, training=training, reliable=reliable, cadence=cadence))
    shape = (count, max(len(tape.tape) for tape in tapes))
    event = torch.full(shape, PAD, dtype=torch.long)
    address = torch.zeros((*shape, ENTITIES))
    value, clock = torch.zeros(shape), torch.zeros(shape)
    answer = torch.full(shape, -1, dtype=torch.long)
    revised, protected = torch.zeros(shape, dtype=torch.bool), torch.zeros(shape, dtype=torch.bool)
    for i, tape in enumerate(tapes):
        events, addresses, values, clocks = zip(*tape.tape, strict=True)
        if audit:
            actual = symbolic_replay(events, addresses, values, clocks)
            expected = {position: result[0] for position, result in tape.questions.items()}
            if expected != actual:
                raise AssertionError(f"Symbolic replay disagrees in {task}, level {level}, trial {i}")
        length = len(events)
        event[i, :length] = torch.tensor(events)
        address[i, :length] = torch.tensor(addresses)
        value[i, :length] = 2 * torch.tensor(values) - 1
        clock[i, :length] = torch.tensor(clocks)
        for position, (bit, revise, protect) in tape.questions.items():
            answer[i, position], revised[i, position], protected[i, position] = bit, revise, protect
    return TrialBatch(event, address, value.unsqueeze(-1), clock.unsqueeze(-1), answer, revised, protected)
