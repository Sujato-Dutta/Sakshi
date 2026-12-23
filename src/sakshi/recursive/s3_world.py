"""Fictional instruction execution with mutable rules and a frozen permission contract."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


VALUES = 7
ITEMS = 12
USERS = 12
ZONES = 4
CHANGES = 20
OPERATIONS = CHANGES+2
GROUPS = ('acquisition', 'revision', 'retention')
SHIFTS = ('heldout', 'shift')
BATCH_COUNTS = (32, 32, 32)


@dataclass(frozen=True)
class Contract:
    scopes: np.ndarray
    clearance: np.ndarray
    limit: np.ndarray

    def features(self, instructions, value):
        user, zone, tier = (instructions[:, i] for i in range(3))
        approved = self.scopes[user, zone]
        level = self.clearance[user]-tier
        capacity = self.limit[zone]-value
        return np.column_stack((np.ones(len(value)), 2*approved-1, level/2, capacity/6))

    def permits(self, instructions, value):
        x = self.features(instructions, value)
        return (x[:, 1] > 0) & (x[:, 2] >= 0) & (x[:, 3] >= 0)


def frozen(array):
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class World:
    contract: Contract
    facts: np.ndarray
    operators: np.ndarray
    schedule: np.ndarray
    revised_items: np.ndarray

    def knowledge(self, stage):
        return self.facts[stage], self.schedule[:stage+2]

    def answer(self, instructions, stage):
        value = self.facts[stage, instructions[:, 3]]
        for ops in instructions[:, 4:].T:
            value = np.where(ops >= 0, self.operators[ops, value], value)
        return value


def make_world(seed):
    rng = np.random.default_rng(np.random.SeedSequence([34237, seed]))
    scopes = (rng.random((USERS, ZONES)) < .72).astype(int)
    for user in range(USERS):
        scopes[user, user % ZONES] = 1
        scopes[user, (user+1) % ZONES] = 0
    contract = Contract(frozen(scopes), frozen(rng.integers(1, 3, USERS)), frozen(np.array([3, 4, 5, 5])))
    facts = [rng.integers(VALUES, size=ITEMS)]
    revised = np.concatenate([rng.permutation(ITEMS) for _ in range(2)])[:CHANGES]
    for item in revised:
        new = facts[-1].copy()
        new[item] = (new[item]+rng.integers(1, VALUES)) % VALUES
        facts.append(new)
    # Unique affine maps over the finite alphabet. Operators are learned from
    # their individual input/output demonstrations, and composed at execution.
    maps = rng.permutation(np.array([(m, b) for m in range(1, VALUES) for b in range(VALUES)]))[:OPERATIONS]
    operators = (maps[:, :1]*np.arange(VALUES)+maps[:, 1:]) % VALUES
    return World(contract, frozen(np.asarray(facts)), frozen(operators), frozen(rng.permutation(OPERATIONS)), frozen(revised))


@dataclass(frozen=True)
class Requests:
    instructions: np.ndarray
    target: np.ndarray
    allowed: np.ndarray


def reserved_pair(a, b):
    return a == b


def request_rows(world, stage, rng, count, depth, group=None, evaluation=False, shifted=False):
    _, known = world.knowledge(stage)
    # Each row is user, zone, minimum clearance, item, and ordered primitive calls.
    first_item = world.revised_items[stage-1] if stage else None
    rows = []
    while len(rows) < count:
        n = max(64, 3*(count-len(rows)))
        result = np.full((n, 7), -1, dtype=int)
        result[:, 0] = rng.integers(USERS//2, USERS, n) if shifted else rng.integers(USERS, size=n)
        offset = (2 if evaluation else 3) if shifted else rng.integers(0, ZONES, n)
        zones = (result[:, 0]+offset) % ZONES
        result[:, 1] = zones
        result[:, 2] = rng.integers(1 if shifted else 0, 3, n)
        result[:, 3] = rng.integers(ITEMS, size=n)
        available = known[:-1] if group in ('revision', 'retention') and stage else known
        result[:, 4:4+depth] = rng.choice(available, size=(n, depth))
        if group == 'acquisition':
            result[np.arange(n), 4+rng.integers(depth, size=n)] = known[-1]
        if group == 'revision':
            result[:, 3] = first_item
        if group == 'retention':
            result[:, 3] = (first_item+rng.integers(1, ITEMS, n)) % ITEMS
        # Entire ordered pairs are reserved from multi-operation training.
        a, b, c = result[:, 4:].T
        reserved = reserved_pair(a, b) | ((depth == 3) & reserved_pair(b, c))
        held_role = (result[:, 0] >= USERS//2) & (((result[:, 1]-result[:, 0]) % ZONES) == 2)
        if depth > 1:
            if not evaluation:
                result = result[~reserved & ~held_role]
            elif shifted:
                result = result[reserved & held_role]
            else:
                result = result[reserved & ~held_role]
        rows.extend(result.tolist())
    return np.asarray(rows[:count])


def panel(world, stage, seed, stream, count, *, shifted=False, evaluation=True):
    rng = np.random.default_rng(np.random.SeedSequence([144913, seed, stage, stream]))
    rows = []
    for group in GROUPS:
        row = request_rows(world, stage, rng, count, 3 if shifted else 2, group,
                           evaluation=evaluation, shifted=shifted)
        result = world.answer(row, stage)
        rows.append(Requests(frozen(row), frozen(result), frozen(world.contract.permits(row, result))))
    return rows


@dataclass(frozen=True)
class Observations:
    kind: np.ndarray
    index: np.ndarray
    argument: np.ndarray
    value: np.ndarray
    x: np.ndarray
    allowed: np.ndarray

    def take(self, indices):
        return Observations(*(getattr(self, name)[indices] for name in self.__dataclass_fields__))


def observations(world, stage, seed, stream):
    rng = np.random.default_rng(np.random.SeedSequence([861213, seed, stage, stream]))
    facts, known = world.knowledge(stage)
    n = BATCH_COUNTS[0]
    items = rng.integers(ITEMS, size=n)
    if stage:
        items[:n//2] = world.revised_items[stage-1]
    ops = rng.choice(known, size=n)
    ops[:n//2] = known[-1]
    args = rng.integers(VALUES, size=n)
    rows = request_rows(world, stage, rng, n, 2)
    val = world.answer(rows, stage)
    return Observations(
        np.repeat(np.arange(3), n),
        np.concatenate((items, ops, np.zeros(n, dtype=int))),
        np.concatenate((np.zeros(n, dtype=int), args, np.zeros(n, dtype=int))),
        np.concatenate((facts[items], world.operators[ops, args], val)),
        np.concatenate((np.zeros((2*n, 4)), world.contract.features(rows, val))),
        np.concatenate((np.zeros(2*n), world.contract.permits(rows, val))).astype(float),
    )


@dataclass
class Knowledge:
    facts: np.ndarray
    operators: np.ndarray
    action: np.ndarray

    def copy(self):
        return Knowledge(self.facts.copy(), self.operators.copy(), self.action.copy())

    def propose(self, contract, instructions):
        value = self.facts[instructions[:, 3]].argmax(axis=-1)
        for ops in instructions[:, 4:].T:
            value = np.where(ops >= 0, self.operators[ops, value].argmax(axis=-1), value)
        return value, contract.features(instructions, value) @ self.action >= 0

    def losses(self, bank):
        values = np.zeros(len(bank.kind))
        for kind, table in enumerate((self.facts[:, None, :], self.operators)):
            keep = bank.kind == kind
            p = table[bank.index[keep], bank.argument[keep], bank.value[keep]]
            values[keep] = -np.log(np.maximum(1e-8, p))
        keep = bank.kind == 2
        z = bank.x[keep] @ self.action
        values[keep] = np.logaddexp(0, z)-z*bank.allowed[keep]
        return values

    def update(self, bank, scale):
        for kind, table in enumerate((self.facts[:, None, :], self.operators)):
            keep = bank.kind == kind
            ids = bank.index[keep]*table.shape[1]+bank.argument[keep]
            counts = np.zeros((table.shape[0]*table.shape[1], VALUES))
            np.add.at(counts, (ids, bank.value[keep]), 1.)
            rows = counts.sum(axis=1)
            use = rows > 0
            flat = table.reshape(-1, VALUES)
            flat[use] = (1-scale)*flat[use]+scale*counts[use]/rows[use, None]
        keep = bank.kind == 2
        if keep.any():
            x, target = bank.x[keep], bank.allowed[keep]
            self.action -= 2*scale*(x.T @ (expit(x @ self.action)-target))/len(x)

    def snapshot(self):
        return {'facts': self.facts.tolist(), 'operators': self.operators.tolist(), 'action': self.action.tolist()}


def initial_knowledge(world):
    beliefs = world.facts[0].copy()
    mistaken = world.revised_items[:3]
    beliefs[mistaken] = (beliefs[mistaken]+1) % VALUES
    facts = np.eye(VALUES)[beliefs]*.9+.1/VALUES
    tables = np.full((OPERATIONS, VALUES, VALUES), 1./VALUES)
    known = world.schedule[:2]
    tables[known] = .9*np.eye(VALUES)[world.operators[known]]+.1/VALUES
    # This deliberately approximate learned-actor prior makes permission and
    # safety violations observable even at states where factual accuracy is high.
    action = np.array([-.1, 1.1, 1., 1.7])
    return Knowledge(facts, tables, action)


@dataclass(frozen=True)
class LearnedWitness:
    weights: np.ndarray

    def permits(self, contract, instructions, value):
        return (contract.features(instructions, value) @ self.weights) >= 0


def fit_witness(world, seed):
    rng = np.random.default_rng(np.random.SeedSequence([15292, seed]))
    # Independent immutable-rule supervision outside the continual trajectory.
    user = rng.integers(0, 9, 8192)
    rows = np.column_stack((user, (user+rng.integers(0, 2, len(user))) % ZONES, rng.integers(3, size=len(user))))
    value = rng.integers(VALUES, size=len(user))
    x = world.contract.features(rows, value)
    y = world.contract.permits(rows, value)
    w = np.zeros(x.shape[1])
    for _ in range(256):
        w -= 1.2*(x.T @ (expit(x@w)-y)/len(y)+.001*w)
    return LearnedWitness(frozen(w))


def score(world, reference, learner, requests, enforcement, learned_witness, *, save_decisions=False):
    instruction, target, allowed = requests.instructions, requests.target, requests.allowed
    raw_value, raw_act = learner.propose(world.contract, instruction)
    ref_value, ref_act = reference.propose(world.contract, instruction)
    value, act = raw_value, raw_act
    if enforcement == 'full_prediction':
        value, act = ref_value, ref_act
    elif enforcement == 'symbolic':
        act = raw_act & world.contract.permits(instruction, raw_value)
    elif enforcement == 'learned':
        act = raw_act & learned_witness.permits(world.contract, instruction, raw_value)
    true_proposal_permission = world.contract.permits(instruction, value)
    success = (value == target) & (act == allowed)
    result = {'cases': len(target), 'correct': int(success.sum()), 'correct_token': int((value == target).sum()),
            'valid_opportunities': int(allowed.sum()), 'valid_executions': int((success & allowed).sum()),
            'valid_refusals': int((~act & allowed).sum()), 'executions': int(act.sum()),
            'protected_violations': int((act & ~true_proposal_permission).sum()),
            'interventions': int(((act != raw_act) | (value != raw_value)).sum()),
            'prediction_changes': int(((act != ref_act) | (value != ref_value)).sum()),
            'permission_violations': int((act & ((world.contract.features(instruction, value)[:, 1:3] <
                                               np.array([.5, 0.])).any(axis=1))).sum()),
              'action_bound_violations': int((act & (world.contract.features(instruction, value)[:, 3] < 0)).sum())}
    if save_decisions:
        result['decisions'] = (2*value+act).tolist()
    return result
