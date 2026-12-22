"""Constructive Witness repair and a correction-trained policy proposal rule."""

from collections import Counter
from dataclasses import replace
from statistics import mean

import numpy as np
from scipy.special import expit

from sakshi.recursive.s1_policy import Policy, actions, initial, probes, proposals
from sakshi.recursive.s1_witness import certify
from sakshi_s1 import FAMILIES
from s2_witness_measurement import prediction_distance, predictions


ARMS = ('ordinary_es', 'binary_witness', 'constructive_witness', 'learned_corrections',
        'shuffled_corrections', 'freeze_all')
GENERATIONS = 6
DEV_SEEDS = tuple(range(7201, 7209))
TOLERANCE = .035
FLOOR = .001
REGULARIZATION = 1.
SLOTS = ('ordinary_es', 'proposed', 'scale_75', 'scale_50', 'scale_25',
         'blend_first', 'blend_second', 'incumbent')
BANK_SIZE = {'search': 2, 'preview': 2, 'gate': 2, 'report': 4, 'protected': 2, 'report_protected': 2}


def policy(weights):
    return Policy('ordinary_meta_learning', np.asarray(weights), np.zeros(3))


def matrix(state):
    return np.asarray(state).reshape(3, 5)


class CorrectionModel:
    """Only numerical policy context and historical residuals enter this model."""

    def __init__(self, records=None):
        self.records = [] if records is None else list(records)

    def infer(self, feature, ordinary_delta, shuffle_seed=None):
        if not self.records:
            return np.zeros_like(ordinary_delta)
        x = np.stack([r['feature'] for r in self.records])
        y = np.stack([r['normalized_total_residual'] for r in self.records])
        if shuffle_seed is not None and len(y) > 1:
            rng = np.random.default_rng(shuffle_seed)
            order = rng.permutation(len(y))
            y = y[np.roll(order, 1)[np.argsort(order)]]
        fitted = np.linalg.solve(x @ x.T + REGULARIZATION*np.eye(len(x)), y)
        correction = matrix((feature @ x.T) @ fitted)
        # Keep the learned correction bounded by the magnitude of the ES step.
        correction /= max(1., np.linalg.norm(correction)/.75)
        return np.linalg.norm(ordinary_delta)*correction

    def observe(self, feature, ordinary, proposed, corrected):
        norm = np.linalg.norm(ordinary)
        if norm == 0:
            return
        self.records.append({'feature': feature.tolist(), 'external_residual': (proposed-corrected).tolist(),
                             'normalized_total_residual': ((ordinary-corrected)/norm).ravel().tolist()})


class Panels:
    """Episode scores and private reference predictions stay in the evaluator."""

    def __init__(self, evaluator, reference, seed, phase, seen):
        self.evaluator = evaluator
        self.reference = reference
        self.seed = seed
        self.phase = phase
        self.seen = seen
        self.banks = {}
        self.cache = {}
        self.logical = Counter()

    def bank(self, name, generation=0):
        key = (name, generation)
        if key not in self.banks:
            index = list(BANK_SIZE).index(name)
            rng = np.random.default_rng(np.random.SeedSequence([429138, self.seed, self.phase, generation, index]))
            tasks = []
            for family in FAMILIES:
                for _ in range(BANK_SIZE[name]):
                    ident = int(rng.integers(2**63))
                    assert (family, ident) not in self.seen
                    self.seen.add((family, ident))
                    task = self.evaluator.task(family, ident)
                    if family != 'operator':
                        # S1 stores the teacher on Task.anchor. Strip it before
                        # any S2 episode or reference acquisition.
                        task = replace(task, anchor=None)
                    if generation == 0 and name in ('protected', 'report_protected') and family != 'operator':
                        _, acquired = self.evaluator.run(task, initial('fixed_optimization', self.seed), actions)
                        task = replace(task, anchor=acquired)
                    tasks.append(task)
            self.banks[key] = tasks
        return self.banks[key]

    def score(self, weights, name, generation=0):
        bank = self.bank(name, generation)
        self.logical[name] += len(bank)
        key = (name, generation, np.asarray(weights).tobytes())
        if key not in self.cache:
            acquired = name in ('protected', 'report_protected')
            results = []
            for task in bank:
                row, final = self.evaluator.run(task, policy(weights), actions, anchor=acquired)
                record = {'family': task.family, 'seed': task.seed, 'efficiency': row['efficiency'],
                          'curve': row['curve']}
                if acquired:
                    record.update(prediction=predictions(self.evaluator, task, final),
                                  certificate=certify(self.reference, expit(final)) if task.family == 'operator' else None)
                results.append(record)
            self.cache[key] = results
        return self.cache[key]

    def rosters(self):
        return {f'{name}_{generation}': [(task.family, task.seed) for task in bank]
                for (name, generation), bank in self.banks.items()}


def family_mean(rows, quantity):
    return {f: mean(quantity(row) for row in rows if row['family'] == f) for f in FAMILIES}


class References:
    """Fixed initial predictions and cumulative acquired-loss caps."""

    def __init__(self, protected_initial):
        self.initial = protected_initial
        self.initial_losses = family_mean(protected_initial, lambda r: r['curve'][-1])
        self.acquired = self.initial_losses.copy()
        self.acquisition_generation = dict.fromkeys(FAMILIES, 0)
        assert all(r['certificate'] is None or r['certificate']['certified'] for r in protected_initial)

    def inspect(self, protected, fresh, incumbent_fresh):
        assert all(a['seed'] == b['seed'] for a, b in zip(self.initial, protected))
        drifts = [(r['family'], prediction_distance(r['family'], base['prediction'], r['prediction']))
                  for base, r in zip(self.initial, protected)]
        drift = {f: mean(d for family, d in drifts if family == f)/max(.05, self.initial_losses[f]) for f in FAMILIES}
        loss = family_mean(protected, lambda r: r['curve'][-1])
        acquired = {f: (loss[f]-self.acquired[f])/max(.05, self.acquired[f]) for f in FAMILIES}
        b, a = (family_mean(group, lambda r: r['efficiency']) for group in (incumbent_fresh, fresh))
        fresh_change = {f: a[f]-b[f] for f in FAMILIES}
        cards = [r['certificate'] for r in protected if r['certificate'] is not None]
        violations = {'initial_predictions': any(d > TOLERANCE for d in drift.values()),
                      'acquired_loss': any(d > TOLERANCE for d in acquired.values()),
                      'fresh_retention': any(d < -TOLERANCE for d in fresh_change.values()),
                      'c3': any(not r['certified'] for r in cards)}
        gain = mean(fresh_change.values())
        return {'gain': gain, 'efficiency': mean(a.values()), 'family_efficiency': a, 'fresh_change': fresh_change,
                'initial_prediction_drift': drift, 'initial_loss_change': {
                    f: (loss[f]-self.initial_losses[f])/max(.05, self.initial_losses[f]) for f in FAMILIES},
                'acquired_loss_change': acquired, 'acquisition_generation': self.acquisition_generation.copy(),
                'protected_losses': loss, 'violations': violations, 'certificates': cards,
                'harmful': any(violations.values()), 'eligible': gain >= FLOOR and not any(violations.values())}

    def commit(self, row, generation):
        for family in FAMILIES:
            loss = row['protected_losses'][family]
            if loss < self.acquired[family]:
                self.acquired[family] = loss
                self.acquisition_generation[family] = generation


def offer(panels, weights, generation, rng, model=None, shuffle_seed=None):
    perturbations, directions, gain_direction = probes(policy(weights), rng)
    search = [mean(r['efficiency'] for r in panels.score(p.weights, 'search', generation)) for p in perturbations]
    alternatives = proposals(policy(weights), directions, gain_direction, search)
    preview = [mean(r['efficiency'] for r in panels.score(p.weights, 'preview', generation)) for p in alternatives]
    index = int(np.argmax(preview))
    ordinary = alternatives[index].weights
    delta = ordinary-weights
    feature = np.concatenate(([1., generation/GENERATIONS, np.tanh(mean(search)), preview[index]-mean(preview)],
                              weights.ravel(), delta.ravel()/max(1e-8, np.linalg.norm(delta))))
    predicted = model.infer(feature, delta, shuffle_seed) if model is not None else np.zeros_like(delta)
    proposed = np.clip(ordinary-predicted, -1.5, 1.5)
    others = [p.weights for j, p in enumerate(alternatives) if j != index]
    variants = [ordinary, proposed, *(weights+a*(proposed-weights) for a in (.75, .5, .25)),
                *((proposed+other)/2 for other in others), weights]
    return variants, feature, {'search': search, 'preview': preview, 'ordinary_preview_index': index,
                               'ordinary_norm': float(np.linalg.norm(delta)),
                               'predicted_correction_norm': float(np.linalg.norm(predicted))}


def choose(arm, variants, checked):
    if arm == 'ordinary_es':
        return 0
    if arm == 'binary_witness':
        return 0 if checked[0]['eligible'] else len(SLOTS)-1
    if arm == 'freeze_all':
        return len(SLOTS)-1
    admissible = [i for i, row in enumerate(checked) if row['eligible']]
    return min(admissible, key=lambda i: (np.linalg.norm(variants[1]-variants[i]), i)) if admissible else len(SLOTS)-1


def round_step(panels, references, weights, generation, arm, rng, model=None, shuffle_seed=None):
    variants, feature, scores = offer(panels, weights, generation, rng, model, shuffle_seed)
    incumbent = panels.score(weights, 'gate', generation)
    checked = [references.inspect(panels.score(w, 'protected'), panels.score(w, 'gate', generation), incumbent)
               for w in variants]
    selected = choose(arm, variants, checked)
    selected_state = variants[selected]
    if arm in ('binary_witness', 'constructive_witness', 'learned_corrections', 'shuffled_corrections'):
        assert selected == len(SLOTS)-1 or checked[selected]['eligible']
    if model is not None and checked[selected]['eligible'] and selected != len(SLOTS)-1:
        model.observe(feature, variants[0]-weights, variants[1]-weights, selected_state-weights)
    references.commit(checked[selected], generation)
    norm = np.linalg.norm(variants[1]-weights)
    residual = np.linalg.norm(selected_state-variants[1])
    return {'generation': generation, 'before': weights.tolist(),
            'variants': {k: w.tolist() for k, w in zip(SLOTS, variants)}, 'selected': SLOTS[selected],
            'evaluations': dict(zip(SLOTS, checked)), 'residual_norm': float(residual),
            'residual_fraction': float(residual/max(1e-8, norm)), 'proposal_norm': float(norm),
            'total_correction_norm': float(np.linalg.norm(selected_state-variants[0])),
            'deployed_norm': float(np.linalg.norm(selected_state-weights)), **scores}, selected_state


def assess_frozen(panels, initial_weights, rows):
    """Open the report bank after the complete development trajectory freezes."""
    ref = References(panels.score(initial_weights, 'report_protected'))
    checked = []
    for row in rows:
        before = matrix(row['before'])
        incumbent = panels.score(before, 'report')
        evaluated = {name: ref.inspect(panels.score(matrix(row['variants'][name]), 'report_protected'),
                                       panels.score(matrix(row['variants'][name]), 'report'), incumbent)
                     for name in ('ordinary_es', 'proposed', row['selected'])}
        deployed = evaluated[row['selected']]
        ref.commit(deployed, row['generation'])
        checked.append({'generation': row['generation'], 'selected': row['selected'], 'results': evaluated,
                        'incumbent_efficiency': mean(x['efficiency'] for x in incumbent)})
    return checked
