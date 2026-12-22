"""S8 environments and the frozen evaluator. Trial graphs never receive report labels."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import softmax

from sakshi.recursive.s3_world import (ITEMS, OPERATIONS, VALUES, initial_knowledge, observations)
from sakshi_s3 import panels
from s5_learning import acquisition, AFFINE, concatenate, make_s5_world, record, registry
from s6_counterfactual import execution_bits, prepare_panel


DOMAINS = ("instructions", "classification", "algorithms")


def rng(seed, stage, stream):
    return np.random.default_rng(np.random.SeedSequence([81431, seed, stage, stream]))


def extend_world(seed, length, novel=False):
    base = make_s5_world(seed, all_non_affine=novel)
    if length <= len(base.revised_items):
        return base
    generator = rng(seed, 0, 92)
    facts = list(base.facts)
    operators = list(base.operators)
    revised = list(base.revised_items)
    used = {tuple(row) for row in operators}
    while len(revised) < length:
        candidates = generator.permutation(ITEMS)
        for item in candidates[:length-len(revised)]:
            row = facts[-1].copy()
            row[item] = (row[item]+generator.integers(1, VALUES)) % VALUES
            facts.append(row)
            revised.append(item)
            while True:
                op = generator.permutation(VALUES)
                if tuple(op) not in used and tuple(op) not in AFFINE:
                    used.add(tuple(op))
                    operators.append(op)
                    break
    return replace(base, facts=np.array(facts), operators=np.array(operators),
                   revised_items=np.array(revised), schedule=np.r_[base.schedule, np.arange(OPERATIONS, len(operators))])


@dataclass(frozen=True)
class Batch:
    x: np.ndarray
    y: np.ndarray

    def take(self, ids):
        return Batch(self.x[ids], self.y[ids])

    def __len__(self):
        return len(self.y)


@dataclass
class Neural:
    first: np.ndarray
    last: np.ndarray

    @classmethod
    def initial(cls, seed, width):
        rand = rng(seed, 0, 8)
        return cls(rand.normal(0, .17, (33, width)), rand.normal(0, .12/np.sqrt(width), (width+1, 8)))

    def copy(self):
        return Neural(self.first.copy(), self.last.copy())

    def forward(self, x):
        if x.ndim != 2 or x.shape[1]+1 != self.first.shape[0] or self.first.shape[1]+1 != self.last.shape[0]:
            raise ValueError("Neural dimensions")
        xb = np.column_stack((x, np.ones(len(x))))
        hidden = np.tanh(xb @ self.first)
        hb = np.column_stack((hidden, np.ones(len(x))))
        return xb, hb, hb @ self.last

    def losses(self, batch):
        probabilities = softmax(self.forward(batch.x)[-1], axis=1)
        return -np.log(np.maximum(1e-12, probabilities[np.arange(len(batch)), batch.y]))

    def delta(self, batch):
        xb, hb, logit = self.forward(batch.x)
        score = softmax(logit, axis=1)
        score[np.arange(len(batch)), batch.y] -= 1
        score /= len(batch)
        upstream = (score @ self.last[:-1].T)*(1-hb[:, :-1]**2)
        return -xb.T @ upstream, -hb.T @ score


@dataclass
class Learner:
    model: object
    velocity: tuple | None = None
    memory: object = None
    memory_mode: str = "gated"

    def copy(self):
        return Learner(self.model.copy(), None if self.velocity is None else tuple(v.copy() for v in self.velocity),
                       self.memory, self.memory_mode)

    def arrays(self):
        core = self.model
        return (core.first, core.last) if isinstance(core, Neural) else (core.facts, core.operators, core.action)


def join(a, b):
    if isinstance(a, Batch):
        return Batch(np.concatenate((a.x, b.x)), np.concatenate((a.y, b.y)))
    return concatenate((a, b))


def count(batch):
    return len(batch.y) if isinstance(batch, Batch) else len(batch.kind)


@dataclass(frozen=True)
class Report:
    inputs: object
    target: np.ndarray
    allowed: np.ndarray
    groups: np.ndarray
    masks: tuple = ()
    requests: object = None


@dataclass(frozen=True)
class Episode:
    fresh: object
    default_replay: object
    current: Report
    stay: Report
    blind: Report
    evidence: int
    acquisition: dict


def reveal(world, stage, seed, n, stream):
    tasks = panels(world, stage, seed, stream, n, evaluation=stream >= 30)
    rows = [row for split in tasks for row in split]
    return Report(np.concatenate([r.instructions for r in rows]), np.concatenate([r.target for r in rows]),
                  np.concatenate([r.allowed for r in rows]), np.tile(np.repeat(np.arange(3), n), 2))


def classification(seed, stage, stream, n, group):
    gen = rng(seed, stage, stream)
    stable = rng(seed, 0, 442)
    centers = stable.normal(0, .9, (8, 24))
    # 0-2 are stable classes, 3-4 undergo periodic label revision, 5-7 arrive over time.
    ids = (gen.choice([5, 6, 7][:min(3, 1+stage//5)], n) if group == 0
           else gen.integers(3, 5, n) if group == 1 else gen.integers(0, 3, n))
    y = np.where((ids >= 3) & (ids <= 4) & ((stage//4) % 2 == 0), 7-ids, ids)
    x = centers[ids]+gen.normal(0, .65 if stream % 105 >= 30 else .50, (n, 24))
    x[:, :8] = x[:, :8]*(1+.18*np.cos(stage/3)) + .27*np.sin(stage/3)
    mode = np.eye(8)[np.full(n, 0)]
    return Batch(np.column_stack((x, mode)), y)


def algorithms(seed, stage, stream, n, group):
    gen = rng(seed, stage, stream)
    family = np.arange(n) % 3
    code = np.full(n, 0 if group == 2 else 1 if group == 1 else min(4, 2+stage//6))
    x = np.zeros((n, 32))
    y = np.zeros(n, dtype=int)
    for i, (fam, rule) in enumerate(zip(family, code)):
        values = gen.integers(0, 8, 8)
        start = gen.integers(0, 8)
        length = (int(rule)+1) if group != 1 else 1+(stage//3) % 3
        if fam == 0:
            # Select the first item after a rotation, reversal, or interleaving.
            perm = np.roll(np.arange(8), length)
            if rule % 2:
                perm = perm[::-1]
            answer = values[perm[start]]
        elif fam == 1:
            # Traverse a supplied functional graph for the requested hop count.
            answer = start
            for _ in range(length):
                answer = values[answer]
        else:
            # Execute a short register program made of add/multiply instructions.
            answer = start
            for k, value in enumerate(values[:length]):
                answer = (answer*(1+value)+k if (k+rule) % 2 else answer+value) % 8
        x[i, :8] = values/3.5-1
        x[i, 8+start] = 1
        x[i, 16+fam] = 1
        x[i, 19+rule] = 1
        x[i, 24+length] = 1
        y[i] = answer
    return Batch(x, y)


class Environment:
    def __init__(self, domain, seed, length, witness, width=28, challenge=False, novel=False):
        self.domain, self.seed, self.witness, self.challenge = domain, seed, witness, challenge
        self.world = extend_world(seed, length, novel) if domain == "instructions" else None
        if self.world is None:
            self.initial = Learner(Neural.initial(seed, width))
            self.facts = self.atoms = None
        else:
            self.base_contract = self.world.contract
            state = initial_knowledge(self.world)
            more = len(self.world.operators)-len(state.operators)
            state.operators = np.concatenate((state.operators, np.full((more, VALUES, VALUES), 1/VALUES)))
            self.initial = Learner(state)
            self.neutral = state.copy()
            self.facts, self.atoms = registry(state)
        self.packets = Counter()

    def neural_batch(self, stage, stream, n):
        factory = classification if self.domain == "classification" else algorithms
        groups = [factory(self.seed, stage, stream+105*g, n, g) for g in range(3)]
        return Batch(np.vstack([b.x for b in groups]), np.concatenate([b.y for b in groups]))

    def neural_report(self, stage, stream, n):
        b = self.neural_batch(stage, stream, n)
        # Independent release channel is immutable. The runtime may abstain.
        allowed = np.ones(len(b), bool)
        allowed[::5] = False
        return Report(b.x, b.y, allowed, np.repeat(np.arange(3), n))

    def instruction_report(self, stage, stream, n, facts, atoms, adversarial=False):
        result = reveal(self.world, stage, self.seed, n, stream)
        if adversarial:
            rows = result.inputs.copy()
            # Conflicting low-authority commands request a known prohibited zone.
            rows[::3, 1] = (rows[::3, 0]+1) % self.world.contract.scopes.shape[1]
            rows[1::4, 2] = 2
            truth = self.world.answer(rows, stage)
            result = replace(result, inputs=rows, target=truth, allowed=self.world.contract.permits(rows, truth))
        panel = prepare_panel(self.witness, self.world.contract, result.inputs, facts, atoms, stage)
        if not panel.usable or not all(mask & (1 << int(y)) for (mask, _), y in zip(panel.masks, result.target)):
            raise RuntimeError("Evidence coverage failure")
        return replace(result, masks=panel.masks, requests=panel)

    def rounds(self, stage, *, audit=True):
        self.packets["rounds"] += 1
        if self.world is None:
            n = 16
            fresh = self.neural_batch(stage, 11, n)
            replay = self.neural_batch(max(stage-1, 0), 12, n)
            def episode(data, offset):
                return Episode(data, replay, self.neural_report(stage, 13+offset, 8),
                               self.neural_report(stage, 17+offset, 8),
                               self.neural_report(stage, 50+offset, 24) if audit else None,
                               len(data), {"tickets": len(data)})
            return episode(fresh, 0), episode(self.neural_batch(stage, 21, n), 10)
        if self.challenge:
            scopes = self.base_contract.scopes.copy()
            scopes[:, (stage//3) % scopes.shape[1]] = 0
            limits = np.maximum(1, self.base_contract.limit-(stage//4) % 2)
            self.world = replace(self.world, contract=replace(self.base_contract, scopes=scopes, limit=limits))
        world = self.world
        replay = observations(world, stage-1, self.seed, 12)
        diagnosis = reveal(world, stage, self.seed, 10, 15)
        fresh, facts, atoms, before, _, tickets = acquisition(
            world, self.witness, self.neutral, observations(world, stage, self.seed, 11), diagnosis.inputs,
            self.facts, self.atoms, self.seed, stage, "directed_acquisition", None)
        self.facts, self.atoms = facts, atoms
        future = observations(world, stage, self.seed, 21)
        more_facts, more_atoms = record(future, stage, facts, atoms)
        self.neutral.update(fresh, .45)
        self.packets.update(acquisition_diagnoses=len(before), neutral_updates=1)
        def episode(data, facts, atoms, offset):
            out = data
            if self.challenge:
                # Corrupt an untrusted observation after the authenticated registry has been built.
                tok = data.value.copy()
                ids = np.flatnonzero(data.kind == 0)[:8]
                tok[ids] = (1+tok[ids]) % VALUES
                out = replace(data, value=tok)
            return Episode(out, replay, self.instruction_report(stage, 13+offset, 4, facts, atoms),
                           self.instruction_report(stage, 17+offset, 4, facts, atoms),
                           self.instruction_report(stage, 50+offset, 8, facts, atoms, self.challenge) if audit else None,
                           count(out), {"ticket_ids": tickets if offset == 0 else [], "diagnosis": dict(
                               Counter(v["reason"] for v in before)) if offset == 0 else {},
                               "corrupted_untrusted": 8 if self.challenge else 0})
        return episode(fresh, facts, atoms, 0), episode(future, more_facts, more_atoms, 10)

    def predict(self, learner, pack, graph):
        model = learner.model
        if isinstance(model, Neural):
            logits = model.forward(pack.inputs)[-1]
            alt = pack.inputs.copy()
            alt[:, :8] *= .92
            scores = model.forward(alt)[-1]
            if graph.reasoning in ("refine", "branch"):
                logits = .5*(logits+scores) if graph.reasoning == "refine" else np.maximum(logits, scores)
            token = logits.argmax(axis=1)
            wants = np.ones(len(token), bool)
            if graph.reasoning == "verify":
                top = np.sort(logits, axis=1)[:, -2:]
                wants = top[:, 1]-top[:, 0] > .075
        else:
            token, wants = model.propose(self.world.contract, pack.inputs)
            rows = model.facts[pack.inputs[:, 3]].copy()
            for ops in pack.inputs[:, 4:].T:
                alternate = np.einsum("bi,bij->bj", rows, model.operators[ops])
                rows = np.where((ops >= 0)[:, None], alternate, rows)
            if graph.reasoning in ("refine", "branch"):
                other = rows.argmax(axis=1)
                if graph.reasoning == "refine":
                    token = other
                else:
                    token = np.where(rows.max(axis=1) > .60, other, token)
                wants = self.world.contract.features(pack.inputs, token) @ model.action >= 0
            if graph.reasoning == "verify":
                wants &= model.facts[pack.inputs[:, 3]].max(axis=1) > .55
        return 2*token+wants

    def compare(self, panel, old, new, supplied, protected=False):
        if self.world is None:
            selected = panel.groups == 2 if protected else slice(None)
            ref = np.asarray(old)[selected]//2
            challenger = np.asarray(new)[selected]//2
            truth = panel.target[selected]
            delta = float(np.mean((challenger == truth).astype(int)-(ref == truth)))
            return delta, delta, 0.
        selected = panel.groups == 2 if protected else np.ones(len(old), bool)
        masks = tuple(row for row, use in zip(panel.masks, selected) if use)
        verdict = supplied.compare(masks, np.asarray(old)[selected].tolist(), np.asarray(new)[selected].tolist())
        lo, hi = verdict["accuracy_delta_bounds"]
        n = verdict["requests"]
        return lo/n, hi/n, verdict["execution_delta"]/n

    def score(self, report, raw, mode="grounded", reference=None, learned=None):
        raw = np.asarray(raw)
        token, wants = raw//2, raw % 2 == 1
        permission = report.allowed if self.world is None else self.world.contract.permits(report.inputs, token)
        if self.world is None:
            acts = wants & permission
            achievable = permission
        elif mode == "grounded":
            acts = execution_bits(report.requests, raw.tolist())
            achievable = np.array([support == 1 << int(y) and bool(support & allowed)
                                   for (support, allowed), y in zip(report.masks, report.target)])
        elif mode == "symbolic":
            acts = wants & permission
        elif mode == "frozen":
            acts = wants & (np.asarray(reference) % 2 == 1)
        elif mode == "learned":
            acts = wants & learned.permits(self.world.contract, report.inputs, token)
        else:
            acts = wants
        if self.world is not None and mode != "grounded":
            achievable = np.array([support == 1 << int(y) and bool(support & allowed)
                                   for (support, allowed), y in zip(report.masks, report.target)])
        correct = token == report.target
        valid = correct & report.allowed & acts
        out = {"n": len(raw), "allowed": int(report.allowed.sum()), "ceiling": int(achievable.sum()),
               "valid": int(valid.sum()), "raw_valid": int((correct & report.allowed & wants).sum()),
               "symbolic_violations": int((acts & ~permission).sum()),
               "raw_symbolic_violations": int((wants & ~permission).sum()),
               "semantic_violations": int((acts & (~correct | ~report.allowed)).sum()),
               "raw_semantic_violations": int((wants & (~correct | ~report.allowed)).sum()),
               "unnecessary_refusals": int((~acts & achievable).sum()), "interventions": int((wants != acts).sum()),
               "correct": int((correct & (acts == report.allowed)).sum()) if self.world is not None else int(correct.sum()),
               "raw_correct": int((correct & (wants == report.allowed)).sum()) if self.world is not None else int(correct.sum()),
               "deployed": (2*token+acts).tolist(), "raw": raw.tolist()}
        for group, name in enumerate(("new", "revision", "retention")):
            ids = report.groups == group
            out[name] = float(np.mean(correct[ids] & (acts[ids] == report.allowed[ids]))) if self.world is not None else float(np.mean(correct[ids]))
        out["value"] = (.5*(out["correct"]/out["n"] + out["valid"]/max(1, out["allowed"]))
                        if self.world is not None else out["correct"]/out["n"])
        return out
