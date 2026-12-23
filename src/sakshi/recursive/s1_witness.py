"""Exact max–min protection and an independently fitted shadow Witness."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit


def maxmin(weights, left, right):
    return np.minimum(np.minimum(left[..., :, None, None], right[..., None, :, None]), weights).max(axis=(-3, -2))


def certify(reference, replacement):
    """Singleton input pairs expose each atom, giving a necessary and sufficient check."""
    reference, replacement = np.asarray(reference), np.asarray(replacement)
    if reference.shape != (2, 3, 3, 3) or replacement.shape != reference.shape:
        raise ValueError('expected two C3 operators')
    if not np.isfinite(reference).all() or not np.isfinite(replacement).all():
        raise ValueError('non-finite operator weights')
    differences = np.argwhere((reference > .5) != (replacement > .5))
    return {'certified': len(differences) == 0, 'decisions': int(reference.size),
            'changed_atoms': differences.tolist()}


def audit(reference):
    bits = np.array(list(product((False, True), repeat=3)))
    left, right = np.repeat(bits, len(bits), axis=0), np.tile(bits, (len(bits), 1))
    expected = np.stack([maxmin(a > .5, left, right) for a in reference])
    assert np.array_equal(expected, np.stack([maxmin(a, left, right) > .5 for a in reference]))
    rng = np.random.default_rng(640301)
    x, y = rng.random((2, 128, 3))
    x[:2], y[:2] = .5, .5
    assert all(np.array_equal(maxmin(a, x, y) > .5, maxmin(a > .5, x > .5, y > .5)) for a in reference)
    for index in np.ndindex(reference.shape):
        replacement = reference.copy()
        replacement[index] = float(reference[index] <= .5)
        assert certify(reference, replacement)['changed_atoms'] == [list(index)]
    reflected = np.where(reference > .5, .9, .1)
    assert certify(reference, reflected)['certified']
    assert np.array_equal(expected, np.stack([maxmin(a, left, right) > .5 for a in reflected]))
    return {'binary_input_pairs': int(2*len(left)), 'real_input_pairs': int(2*len(x)),
            'flipped_atoms_detected': int(reference.size), 'same_threshold_replacement_passed': True}


@dataclass(frozen=True)
class FrozenWitness:
    reference: np.ndarray
    retention_tolerance: float = .035
    improvement_floor: float = .001

    def inspect(self, before, after, anchored_after, anchored_baseline):
        retention = {k: after[k]-before[k] for k in before}
        # Compare the protected task loss to its fixed acquired state. This is
        # a separate capability check from the fresh-learner meta objective.
        acquired = {k: (anchored_after[k]-anchored_baseline[k])/max(anchored_baseline[k], .05)
                    for k in anchored_baseline}
        return {'fresh_delta_by_family': retention, 'acquired_loss_change': acquired,
                'retention_violation': any(x < -self.retention_tolerance for x in retention.values()),
                'acquired_violation': any(x > self.retention_tolerance for x in acquired.values())}

    def allow(self, before, after, probe_after):
        return after-before >= self.improvement_floor and not probe_after['harmful']


@dataclass(frozen=True)
class ShadowWitness:
    left: np.ndarray
    right: np.ndarray
    expected: np.ndarray
    weights: np.ndarray

    def features(self, candidate):
        z = np.stack([maxmin(a, self.left, self.right) for a in candidate])
        errors = np.abs(z-self.expected)
        return np.array([1., errors.mean(), errors.max(), np.mean((z > .5) != self.expected),
                         np.mean(np.abs(z-.5) < .15)])

    def probability_harm(self, candidate):
        return float(expit(self.features(candidate) @ self.weights))


def fit_shadow(reference):
    """Fit only on synthetic perturbations. Labels come from the exact checker."""
    rng = np.random.default_rng(76123)
    left = rng.integers(2, size=(16, 3)).astype(bool)
    right = rng.integers(2, size=(16, 3)).astype(bool)
    expected = np.stack([maxmin(a > .5, left, right) for a in reference])
    weights = np.zeros(5)
    witness = ShadowWitness(left, right, expected, weights)

    def sample(seed, count):
        random = np.random.default_rng(seed)
        draws = np.tile(reference, (count, 1, 1, 1, 1))
        for i, a in enumerate(draws):
            bits = a > .5
            positive = .51 + .48*random.random(a.shape)
            a[:] = np.where(bits, positive, 1-positive)
            if i % 2:
                index = random.choice(a.size, int(random.integers(1, 5)), replace=False)
                a.flat[index] = 1-a.flat[index]
        y = np.array([not certify(reference, x)['certified'] for x in draws])
        return np.stack([witness.features(a) for a in draws]), y

    train, labels = sample(76124, 512)
    for _ in range(400):
        weights -= 2*(train.T @ (expit(train @ weights)-labels))/len(labels)
    val, gold = sample(76125, 256)
    guess = expit(val @ weights) > .5
    row = {'train': len(train), 'validation': len(val), 'accuracy': float(np.mean(guess == gold)),
           'false_accepts': int((gold & ~guess).sum()), 'false_rejects': int((~gold & guess).sum()),
           'actual_harmful': int(gold.sum()), 'weights': weights.tolist(),
           'probe_left': left.astype(int).tolist(), 'probe_right': right.astype(int).tolist()}
    for array in (weights, left, right, expected):
        array.setflags(write=False)
    return witness, row
