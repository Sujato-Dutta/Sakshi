"""Matched sign-certified ES probes with the frozen S6 promotion rule."""

import numpy as np

from sakshi.recursive.s1_policy import META_RATE, PROBE_RADIUS, Policy, probes, proposals
from sakshi.recursive.s3_learning import evaluate, utility
from sakshi.recursive.s4_proposal import bounded_replacement
from s5_learning import update_learner
from s6_counterfactual import (SLOT, actual, feedback_record, packed, preview_target,
                               shape_from_evidence)


ARMS = ('neutral_fixed_es', 'execution_witness_es', 'certified_utility_es',
        'persistent_certified_es', 'privileged_utility_es')


def exact_utility(panel, predictions, labels):
    target, permitted = labels
    correct, valid = actual(panel, predictions, target, permitted)
    return .5*(correct/len(predictions)+valid/max(1, int(permitted.sum())))


def signed_margins(supplied, panel, predictions):
    if not panel.usable:
        return [0., 0.], [None, None]
    pairs = [supplied.probe(panel.masks, predictions[i+1], predictions[i]) for i in (0, 2)]
    return [p.credit for p in pairs], [p._asdict() for p in pairs]


def paired_candidates(weights, directions, deltas):
    """The original S1/S6 ES rule, applied once to each signed reward difference."""
    multipliers = np.clip(np.asarray(deltas)/(2*PROBE_RADIUS), -.5, .5)
    gradients = multipliers[:, None, None]*directions
    return [weights, *(np.clip(weights+META_RATE*g, -1.5, 1.5)
                       for g in (gradients.mean(axis=0), *gradients))]


def candidates(probe_module, promotion, world, reference, state, weights, packet, coefficient, arm, seed, stage):
    fresh, replay, bias = (packet[k] for k in ('fresh', 'replay', 'bias'))
    search, preview = (packet[k] for k in ('search', 'preview'))
    features = shape_from_evidence(state, fresh, replay, packet['facts'], packet['atoms'], stage)
    order = np.random.SeedSequence([69230, seed, stage])
    perturb_rng = np.random.default_rng(np.random.SeedSequence([4516, seed, stage]))
    base = Policy('ordinary_meta_learning', weights, np.zeros(3))
    perturbations, directions, gain = probes(base, perturb_rng)
    initial, steps = update_learner(state, weights, fresh, replay, order, bias)
    prior_search = packed(initial, world.contract, search)
    search_scores, predictions = [], []
    for probe in perturbations:
        learner, _ = update_learner(state, probe.weights, fresh, replay, order, bias)
        recommendation = packed(learner, world.contract, search)
        predictions.append(recommendation)
        if arm == 'neutral_fixed_es':
            search_scores.append(utility(evaluate(world, reference, learner, packet['search_report'], 'symbolic', None)))
        elif arm == 'execution_witness_es':
            verdict = promotion.compare(search.masks, prior_search, recommendation) if search.usable else None
            search_scores.append(verdict['execution_delta']/len(recommendation) if verdict else 0.)
        elif arm == 'privileged_utility_es':
            search_scores.append(exact_utility(search, recommendation, preview_target(packet['search_report'])))
    if arm in ('certified_utility_es', 'persistent_certified_es'):
        deltas, live_bounds = signed_margins(probe_module, search, predictions)
    else:
        deltas = [search_scores[i]-search_scores[i+1] for i in (0, 2)]
        live_bounds = None
    if arm in ('neutral_fixed_es', 'execution_witness_es'):
        # Preserve the original per-probe floating point arithmetic exactly.
        slate = [weights, *(p.weights for p in proposals(base, directions, gain, search_scores))]
    else:
        slate = paired_candidates(weights, directions, deltas)
    original = slate.copy()
    clipping = 'original'
    if coefficient is not None and np.any(coefficient):
        slate[SLOT], clipping = bounded_replacement(weights, slate[SLOT]-weights, features@coefficient)
    assert np.allclose(np.linalg.norm((np.asarray(slate)-weights).reshape(4, -1), axis=1),
                       np.linalg.norm((np.asarray(original)-weights).reshape(4, -1), axis=1), atol=1e-9, rtol=0)
    learners, schedule = [initial], [steps]
    for weights_trial in slate[1:]:
        branch, selected_steps = update_learner(state, weights_trial, fresh, replay, order, bias)
        learners.append(branch)
        schedule.append(selected_steps)
    predictions_preview = [packed(learner, world.contract, preview) for learner in learners]
    comparisons = [promotion.compare(preview.masks, predictions_preview[0], pred) if preview.usable else None
                   for pred in predictions_preview]
    neutral_preview = None
    if arm == 'neutral_fixed_es':
        neutral_preview = [utility(evaluate(world, reference, learner, packet['preview_report'], 'symbolic', None))
                           for learner in learners]
        winner = int(np.argmax(neutral_preview))
    else:
        candidate = promotion.select(preview.masks, predictions_preview[0], predictions_preview) if preview.usable else None
        winner = 0 if candidate is None else candidate
    records = [feedback_record(features, p-weights, c) for p, c in zip(slate, comparisons)]
    return learners[winner], slate[winner], learners, {
        'generation': stage, 'base_policy': weights.tolist(), 'slate': [p.tolist() for p in slate],
        'original_slate': [p.tolist() for p in original], 'selected': winner, 'live_search_scores': search_scores,
        'live_pair_feedback': deltas, 'live_certified_bounds': live_bounds, 'directions': directions.tolist(),
        'search_predictions': predictions, 'packed_preview': predictions_preview, 'comparison': comparisons,
        'neutral_preview': neutral_preview, 'slot_status': clipping, 'schedule': schedule[winner],
        'records': [r for r in records if r is not None]}


def search_audit(probe_module, row, panel, labels):
    predicted = row['search_predictions']
    results = []
    for i in (0, 2):
        old, new = predicted[i+1], predicted[i]
        actual_delta = exact_utility(panel, new, labels)-exact_utility(panel, old, labels)
        bound = probe_module.probe(panel.masks, old, new)
        lo, hi, credit, executions = bound
        assert lo-1e-12 <= actual_delta <= hi+1e-12
        assert credit*actual_delta >= -1e-12 and abs(credit) <= abs(actual_delta)+1e-12
        applied = row['live_pair_feedback'][i//2]
        results.append({'lower': lo, 'upper': hi, 'credit': credit, 'execution_only_delta': executions,
                        'true_utility_delta': actual_delta, 'applied_feedback': applied})
    return results


def slate_quality(panel, predictions, labels):
    values = [exact_utility(panel, pred, labels) for pred in predictions]
    return {'preview_utility': values, 'best_candidate_lift': max(values)-values[0],
            'mean_candidate_lift': float(np.mean(values[1:]))-values[0]}
