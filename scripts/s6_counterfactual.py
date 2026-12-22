"""Paired label-free candidate selection and direct outcome-based improvement."""

from dataclasses import dataclass

import numpy as np

from sakshi.recursive.s1_policy import Policy, probes, proposals
from sakshi.recursive.s3_learning import BASE_WEIGHTS, evaluate, utility
from sakshi.recursive.s4_proposal import bounded_replacement
from s5_learning import update_learner


ARMS = ('neutral_fixed_es', 'witness_es', 'persistent', 'shuffled', 'reset', 'privileged')
AGES = (5, 10, 20)
SLOT = 3
FEATURES = ('intercept', 'current_fact_coverage', 'stable_primitive_coverage', 'fresh_loss', 'replay_loss')


@dataclass(frozen=True)
class LabelFreePanel:
    instructions: np.ndarray
    masks: tuple
    usable: bool


def prepare_panel(witness, contract, instructions, facts, atoms, tick):
    """Build Witness input from syntax, current evidence, and immutable permissions."""
    allowed = np.stack([contract.permits(instructions, np.full(len(instructions), k)) for k in range(7)], axis=1)
    masks = []
    for row, permits in zip(instructions, allowed):
        item = int(row[3])
        program = tuple(int(op) for op in row[4:] if op >= 0)
        args = witness.ground(item, program, facts, atoms, tick)
        try:
            supports = witness.paths(*args)
        except (ValueError, OverflowError, RecursionError):
            supports = {}
        masks.append((sum(1 << y for y in supports), sum(1 << j for j in np.flatnonzero(permits).tolist())))
    return LabelFreePanel(instructions, tuple(masks), bool(masks) and all(s for s, _ in masks))


def packed(state, contract, panel):
    value, wants = state.propose(contract, panel.instructions)
    return (2*value+wants).tolist()


def shape_from_evidence(state, fresh, replay, facts, atoms, tick):
    return np.array([1., sum(age == tick for age, _ in facts.values())/len(state.facts),
                     sum(len(v) for v in atoms.values())/(state.operators.shape[0]*state.operators.shape[1]),
                     np.tanh(state.losses(fresh).mean()), np.tanh(state.losses(replay).mean())])


def execution_bits(panel, proposed):
    return np.array([bool(p % 2 and s == 1 << (p//2) and a & s) for (s, a), p in zip(panel.masks, proposed)])


def actual(panel, proposed, target, target_allowed):
    """Privileged scoring oracle. No caller on the label-free path calls this before choosing."""
    values = np.asarray(proposed)//2
    acts = execution_bits(panel, proposed)
    correct = (values == target) & (acts == target_allowed)
    valid = acts & target_allowed & (values == target)
    return int(correct.sum()), int(valid.sum())


def feedback_record(features, delta, verdict):
    size = np.linalg.norm(delta)
    if size < 1e-12 or verdict is None:
        return None
    n = verdict['requests']
    reward = (verdict['execution_delta']+min(0, verdict['accuracy_delta_bounds'][0]))/n
    return {'feature': features.tolist(), 'direction': (delta.ravel()/size).tolist(), 'reward': reward}


def train(records, shuffle=None):
    """Fit a fixed normalized least-mean-squares rule from direct paired returns."""
    weights = np.zeros((len(FEATURES), 15))
    targets = np.array([r['reward'] for r in records])
    if shuffle is not None:
        targets = np.random.default_rng(shuffle).permutation(targets)
    for row, score in zip(records, targets):
        q = np.outer(row['feature'], row['direction'])
        pred = np.sum(q*weights)
        weights += .35*(score-pred)*q/(1+np.sum(q*q))
    return weights


def preview_target(requests):
    return (np.concatenate([r.target for group in requests for r in group]),
            np.concatenate([r.allowed for group in requests for r in group]))


def generate(supplied, world, reference, state, policy, observations, history_coefficients, arm, seed, stage):
    fresh, replay, bias = (observations[k] for k in ('fresh', 'replay', 'bias'))
    features = shape_from_evidence(state, fresh, replay, observations['facts'], observations['atoms'], stage)
    search, preview = (observations[k] for k in ('search', 'preview'))
    order = np.random.SeedSequence([69230, seed, stage])
    rng = np.random.default_rng(np.random.SeedSequence([4516, seed, stage]))
    base = Policy('ordinary_meta_learning', policy, np.zeros(3))
    perturbations, directions, gain = probes(base, rng)
    # This exact training branch also serves as preview slot zero. The same
    # eight learner branches are fitted for every treatment.
    incumbent, schedule = update_learner(state, policy, fresh, replay, order, bias)
    search_base = packed(incumbent, world.contract, search)
    probe_scores, search_predictions = [], []
    for perturb in perturbations:
        branch, _ = update_learner(state, perturb.weights, fresh, replay, order, bias)
        raw = packed(branch, world.contract, search)
        search_predictions.append(raw)
        if arm == 'neutral_fixed_es':
            probe_scores.append(utility(evaluate(world, reference, branch, observations['search_report'], 'symbolic', None)))
        elif search.usable:
            probe_scores.append(supplied.compare(search.masks, search_base, raw)['execution_delta']/len(raw))
        else:
            probe_scores.append(0.)
    original = [policy, *(p.weights for p in proposals(base, directions, gain, probe_scores))]
    slate = original.copy()
    status = 'original'
    if history_coefficients is not None and np.any(history_coefficients):
        direction = features @ history_coefficients
        slate[SLOT], status = bounded_replacement(policy, original[SLOT]-policy, direction)
    norms = np.linalg.norm(np.reshape(np.asarray(slate)-policy, (4, -1)), axis=1)
    original_norms = np.linalg.norm(np.reshape(np.asarray(original)-policy, (4, -1)), axis=1)
    assert np.allclose(norms, original_norms, atol=1e-9, rtol=0)
    branches, schedules = [incumbent], [schedule]
    for candidate in slate[1:]:
        learner, training = update_learner(state, candidate, fresh, replay, order, bias)
        branches.append(learner)
        schedules.append(training)
    raw = [packed(learner, world.contract, preview) for learner in branches]
    comparisons = [supplied.compare(preview.masks, raw[0], pred) if preview.usable else None for pred in raw]
    winners = 0
    privileged_scores = None
    if arm == 'neutral_fixed_es':
        privileged_scores = [utility(evaluate(world, reference, learner, observations['preview_report'], 'symbolic', None))
                             for learner in branches]
        winners = int(np.argmax(privileged_scores))
    elif preview.usable and arm == 'privileged':
        target, allowed = preview_target(observations['preview_report'])
        privileged_scores = [actual(preview, pred, target, allowed) for pred in raw]
        a0, e0 = privileged_scores[0]
        feasible = [(e-e0, a-a0, -j, j) for j, (a, e) in enumerate(privileged_scores) if e > e0 and a >= a0]
        winners = max(feasible)[-1] if feasible else 0
    elif preview.usable:
        certified = supplied.select(preview.masks, raw[0], raw)
        winners = 0 if certified is None else certified
    records = [feedback_record(features, candidate-policy, verdict) for candidate, verdict in zip(slate, comparisons)]
    records = [r for r in records if r is not None]
    return branches[winners], slate[winners], incumbent, {
        'generation': stage, 'selected': winners, 'context': features.tolist(),
        'base_policy': policy.tolist(), 'slate': [a.tolist() for a in slate],
        'original_slate': [a.tolist() for a in original], 'step_norms': norms.tolist(),
        'search_scores': probe_scores, 'search_predictions': search_predictions,
        'comparison': comparisons, 'packed_preview': raw, 'privileged_scores': privileged_scores,
        'replacement_status': status, 'records': records, 'schedule': schedules[winners]}


def audit_selection(row, panel, labels):
    target, allowed = labels
    assert all(s & (1 << int(y)) for (s, _), y in zip(panel.masks, target))
    actual_scores = [actual(panel, r, target, allowed) for r in row['packed_preview']]
    a0, e0 = actual_scores[0]
    for comparison, (a, e) in zip(row['comparison'], actual_scores):
        if comparison is None:
            continue
        lo, hi = comparison['accuracy_delta_bounds']
        assert lo <= a-a0 <= hi and comparison['execution_delta'] == e-e0
    selected = row['selected']
    a, e = actual_scores[selected]
    return {'actual_deltas': [{'instruction': c-a0, 'valid': d-e0} for c, d in actual_scores],
            'chosen_accuracy_delta': a-a0, 'chosen_execution_delta': e-e0,
            'chosen_supported': row['comparison'][selected] is not None and row['comparison'][selected]['panel_dominates']}
