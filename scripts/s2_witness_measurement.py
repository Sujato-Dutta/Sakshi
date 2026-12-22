"""Historical risk replay and a separate synthetic conditional-risk diagnostic."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_hermitenorm, xlogy

from sakshi_s1 import FAMILIES, SEEDS
from sakshi.recursive.s1_tasks import PACKET, STEPS


QUERY = slice((STEPS+1)*PACKET, None)
MODES = ('sampled_labels', 'teacher_conditional', 'acquired_predictions')


def binary_risk(logits, probability):
    return np.logaddexp(0, logits)-probability*logits


def predictions(evaluator, task, weights):
    x = task.x[QUERY]
    if task.family != 'operator':
        return x @ weights
    atoms = expit(weights)
    ends = []
    for branch, length in enumerate(task.lengths):
        state = x[:, branch, 0]
        for i in range(1, length):
            state = evaluator.forward(state, x[:, branch, i], atoms[0])
        ends.append(state)
    return evaluator.forward(*ends, atoms[1])


def prediction_distance(family, frozen, replacement):
    if family == 'linear_classification':
        distance = binary_risk(replacement, expit(frozen))-binary_risk(frozen, expit(frozen))
    elif family == 'sinusoid_regression':
        distance = .5*(replacement-frozen)**2
    else:
        p, q = (np.clip(a, 1e-12, 1-1e-12) for a in (frozen, replacement))
        distance = xlogy(p, p/q)+xlogy(1-p, (1-p)/(1-q))
    return max(0., float(np.mean(distance)))


def conditional_risk(evaluator, task, weights):
    """Evaluate expected query loss given the features under the original teacher."""
    if task.family == 'operator':
        return float(evaluator.loss(task, weights, QUERY).mean())
    teacher = task.x[QUERY] @ task.anchor
    z = predictions(evaluator, task, weights)
    if task.family == 'linear_classification':
        return float(binary_risk(z, expit(teacher)).mean())
    return float(.5*np.mean((z-teacher)**2+.12**2))


def historical_panel(evaluator, row, tolerance, minimum_gain, conditional_evaluator):
    records = {}
    for old, new in zip(row['episodes']['protected_incumbent'], row['episodes']['protected_candidate']):
        assert (old['family'], old['task_seed']) == (new['family'], new['task_seed'])
        task = evaluator.task(old['family'], old['task_seed'])
        a, b = (np.asarray(r['final_weights']) for r in (old, new))
        measured = [float(evaluator.loss(task, w, QUERY).mean()) for w in (a, b)]
        assert np.allclose(measured, [old['curve'][-1], new['curve'][-1]], rtol=0, atol=1e-12)
        conditional = [conditional_evaluator(evaluator, task, w) for w in (a, b)]
        similarity_loss = prediction_distance(task.family, predictions(evaluator, task, a),
                                              predictions(evaluator, task, b))
        records.setdefault(task.family, []).append({
            'task_seed': task.seed, 'sampled': measured, 'conditional': conditional,
            'distance': similarity_loss})
    output = {}
    for mode in MODES:
        changes = {}
        for family, group in records.items():
            if mode == 'acquired_predictions':
                baseline = np.mean([r['sampled'][0] for r in group])
                delta = np.mean([r['distance'] for r in group])
            else:
                key = 'sampled' if mode == 'sampled_labels' else 'conditional'
                baseline, current = np.mean([r[key] for r in group], axis=0)
                delta = current-baseline
            changes[family] = float(delta/max(.05, baseline))
        loss_violation = any(v > tolerance for v in changes.values())
        harmful = loss_violation or row['retention_violation'] or row['certificate_failed']
        output[mode] = {'family_change': changes, 'acquired_violation': loss_violation,
                        'harmful': harmful, 'would_accept': not harmful and row['delta'] >= minimum_gain}
    assert output['sampled_labels']['harmful'] == row['harmful']
    return {'measurements': output, 'protected_tasks': records, 'held_fixed_delta': row['delta'],
            'held_fixed_retention_violation': row['retention_violation'],
            'held_fixed_c3_violation': row['certificate_failed']}


def historical_replay(evaluator, snapshots, tolerance, minimum_gain, *, conditional_evaluator=conditional_risk):
    rows = []
    for seed in SEEDS:
        track = snapshots['recursive_witness', seed]
        for frozen, blind in zip(track['frozen']['generations'], track['blind']['generations']):
            a, b = (historical_panel(evaluator, item, tolerance, minimum_gain, conditional_evaluator)
                    for item in (frozen['gate'], blind))
            assert a['measurements']['sampled_labels']['would_accept'] == frozen['accepted']
            rows.append({'seed': seed, 'generation': frozen['generation'], 'historically_accepted': frozen['accepted'],
                         'historically_blind_harmful': blind['harmful'],
                         'historically_beneficial_rejection': not frozen['accepted'] and not blind['harmful']
                         and blind['delta'] >= minimum_gain, 'gate': a, 'blind': b})
    result = {}
    for mode in MODES:
        gates = [r['gate']['measurements'][mode] for r in rows]
        blinds = [r['blind']['measurements'][mode] for r in rows]
        result[mode] = {
            'accepted': sum(x['would_accept'] for x in gates),
            'historical_harmful_accepts_blocked': sum(r['historically_accepted'] and r['historically_blind_harmful']
                                                     and not g['would_accept'] for r, g in zip(rows, gates)),
            'historical_beneficial_rejections_recovered': sum(r['historically_beneficial_rejection'] and g['would_accept']
                                                             for r, g in zip(rows, gates)),
            'accepted_harmful_under_own_blind_measure': sum(a['would_accept'] and b['harmful']
                                                           for a, b in zip(gates, blinds)),
            'accepted_harmful_under_conditional_blind_measure': sum(g['would_accept'] and
                                                                  r['blind']['measurements']['teacher_conditional']['harmful']
                                                                  for g, r in zip(gates, rows))}
    return {'summary': result, 'rows': rows, 'conditional_scoring_only': True}


def synthetic(tolerance):
    """An independent construction with known population risk increases."""
    x, w = roots_hermitenorm(128)
    w /= np.sqrt(2*np.pi)
    teacher_weight = 1.6
    teacher_loss = float(w @ binary_risk(teacher_weight*x, expit(teacher_weight*x)))

    def excess(weight):
        return (float(w @ binary_risk(weight*x, expit(teacher_weight*x)))-teacher_loss)/teacher_loss

    rng = np.random.default_rng(730651)
    weights = [teacher_weight]+[
        brentq(lambda b: excess(b)-target, teacher_weight, 8.) for target in (.02, .0566, .0896)]
    counts = np.zeros((len(weights), 2), dtype=np.int64)
    for _ in range(100):
        features = rng.normal(size=(1000, 48))
        logits = teacher_weight*features
        probability = expit(logits)
        labels = rng.random(features.shape) < probability
        for j, target in enumerate((labels, probability)):
            base = binary_risk(logits, target).mean(axis=1)
            for i, learner in enumerate(weights):
                gap = binary_risk(learner*features, target).mean(axis=1)-base
                counts[i, j] += np.count_nonzero(gap <= tolerance*np.maximum(.05, base))
    return {'panels_per_condition': 100000, 'panel_size': 48, 'tolerance': tolerance,
            'construction': 'one Gaussian feature, logistic slope perturbations calibrated by Gaussian quadrature',
            'rows': [{'risk_increase': excess(wgt), 'candidate_weight': wgt,
                      'sampled_acceptance': int(sample)/100000, 'conditional_acceptance': int(cond)/100000}
                     for wgt, (sample, cond) in zip(weights, counts)]}
