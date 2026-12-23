"""S4 history, training-only context, and bounded proposal generation."""

from dataclasses import dataclass, field

import numpy as np

from .s3_world import ITEMS, OPERATIONS, VALUES


CONTEXT = ('observed_primitive_coverage', 'current_new_primitive_coverage', 'acquisition_error',
           'revision_error', 'retention_error')
BOUND = 1.5
RIDGE = 1.


@dataclass
class Evidence:
    facts: dict = field(default_factory=dict)
    operators: dict = field(default_factory=dict)

    @classmethod
    def initialize(cls, reference):
        known = np.flatnonzero(reference.operators.max(axis=(1, 2)) > 1./VALUES)
        return cls(operators={int(op): {v: int(target) for v, target in
                                       enumerate(reference.operators[op].argmax(axis=1))} for op in known})

    def observe(self, fresh, replay, schedule, stage):
        for step in schedule['selected_observations']:
            for bank, indices, time in ((replay, step['replay'], stage-1), (fresh, step['fresh'], stage)):
                for i in indices:
                    kind, key, arg, target = (int(getattr(bank, name)[i]) for name in ('kind', 'index', 'argument', 'value'))
                    if kind == 0 and (key not in self.facts or self.facts[key][0] <= time):
                        self.facts[key] = time, target
                    elif kind == 1:
                        prior = self.operators.setdefault(key, {})
                        assert arg not in prior or prior[arg] == target
                        prior[arg] = target

    def snapshot(self):
        return {'facts': self.facts, 'operators': self.operators}


def training_context(knowledge, evidence, fresh):
    primitive = fresh.kind == 1
    facts = fresh.kind == 0
    hints = np.array([evidence.facts.get(int(i), (-1, -1))[1] for i in fresh.index])
    known_ops = np.isin(fresh.index, list(evidence.operators))
    new_ops = np.unique(fresh.index[primitive & ~known_ops])
    new_rows = {(op, arg) for op, arg in zip(fresh.index[primitive & ~known_ops], fresh.argument[primitive & ~known_ops])}
    incorrect = np.zeros(len(fresh.kind), dtype=bool)
    incorrect[primitive] = (knowledge.operators[fresh.index[primitive], fresh.argument[primitive]].argmax(-1)
                            != fresh.value[primitive])
    incorrect[facts] = knowledge.facts[fresh.index[facts]].argmax(-1) != fresh.value[facts]
    acquisition = primitive & ~known_ops
    # When all current primitives have some prior evidence, measure their
    # still-unobserved rows. No hidden distinction between new and old tasks is needed.
    unobserved = np.array([arg not in evidence.operators.get(int(op), {}) for op, arg in
                          zip(fresh.index, fresh.argument)])
    if not acquisition.any():
        acquisition = primitive & unobserved
    measurable = hints >= 0
    revision = facts & measurable & (hints != fresh.value)
    retention = (facts & measurable & (hints == fresh.value)) | (primitive & ~unobserved)

    def error(mask):
        return float(incorrect[mask].mean()) if mask.any() else 0.

    return np.array([sum(len(rows) for rows in evidence.operators.values())/(OPERATIONS*VALUES),
                     len(new_rows)/max(1, len(new_ops)*VALUES), error(acquisition), error(revision), error(retention)])


def fit_history(prototype, records, shuffle=None):
    model = prototype.Proposer(15, len(CONTEXT), ridge=RIDGE)
    scores = [(r['plus'], r['minus']) for r in records]
    if shuffle is not None:
        order = np.random.default_rng(shuffle).permutation(len(scores))
        scores = [scores[i] for i in order]
    for row, (plus, minus) in zip(records, scores):
        model.observe(row['context'], row['delta'], plus, minus)
    return model


def observed_pair(context, delta, plus, minus):
    return {'context': context.tolist(), 'delta': delta.ravel().tolist(), 'plus': plus, 'minus': minus}


def mean_direction(records):
    result = np.zeros(15)
    for row in records:
        movement = np.asarray(row['delta'])
        norm = np.linalg.norm(movement)
        result += (row['plus']-row['minus'])*movement/(2*norm**2)
    return result/max(1, len(records))


def bounded_replacement(weights, fallback, direction):
    """Match the norm of the actual bounded ES step within the same box."""
    norm, length = np.linalg.norm(fallback), np.linalg.norm(direction)
    if norm < 1e-12 or length < 1e-12:
        return weights+fallback, 'fallback_zero'
    direction = np.asarray(direction).reshape(weights.shape)*norm/length
    first = np.clip(weights+direction, -BOUND, BOUND)
    if abs(np.linalg.norm(first-weights)-norm) < 1e-11:
        return first, 'exact'
    # The norm along the clipped ray is monotone. If its saturation point
    # cannot reach the matched norm, retain the original candidate.
    saturation = np.where(direction > 0, BOUND, np.where(direction < 0, -BOUND, weights))
    if np.linalg.norm(saturation-weights) < norm-1e-12:
        return weights+fallback, 'fallback_infeasible'
    lo, hi = 1., 2.
    while np.linalg.norm(np.clip(weights+hi*direction, -BOUND, BOUND)-weights) < norm-1e-12:
        hi *= 2.
    for _ in range(48):
        mid = (lo+hi)/2
        if np.linalg.norm(np.clip(weights+mid*direction, -BOUND, BOUND)-weights) < norm-1e-12:
            lo = mid
        else:
            hi = mid
    return np.clip(weights+hi*direction, -BOUND, BOUND), 'corrected_clipping'
