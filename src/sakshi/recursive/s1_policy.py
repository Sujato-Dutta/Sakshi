"""Data-only learning policies and fixed-cost proposal rules."""

from dataclasses import dataclass

import numpy as np

from .s1_tasks import PACKET, STEPS


ARMS = ('recursive_witness', 'fixed_optimization', 'uniform_sampling', 'manual_curriculum',
        'ordinary_meta_learning', 'unrestricted')
STATIC = ('fixed_optimization', 'uniform_sampling', 'manual_curriculum')
RECURSIVE = ('recursive_witness', 'unrestricted')
BASE_RATE = {'operator': .55, 'linear_classification': .45, 'sinusoid_regression': .55}
PROBE_RADIUS = .24
GAIN_RADIUS = .35
META_RATE = .40


@dataclass(frozen=True)
class Policy:
    arm: str
    weights: np.ndarray
    updater: np.ndarray

    def snapshot(self):
        return {'weights': self.weights.tolist(), 'updater': self.updater.tolist()}


def initial(arm, seed):
    rng = np.random.default_rng(seed)
    return Policy(arm, rng.normal(0, .035, size=(3, 5)), np.zeros(3))


def actions(policy, family, step, losses, last_gain):
    """Heads control difficulty selection, replay slots, and SGD scale."""
    progress = step / (STEPS-1)
    features = np.array([1., 2*progress-1, np.tanh(losses[:PACKET].mean()),
                         np.tanh(losses[PACKET:].mean() - losses[:PACKET].mean()), np.tanh(5*last_gain)])
    bias, replay, rate = np.tanh(policy.weights @ features)
    base = BASE_RATE[family]
    if policy.arm == 'fixed_optimization':
        return 0., 0, base
    if policy.arm == 'uniform_sampling':
        return 0., 3, base
    if policy.arm == 'manual_curriculum':
        return 2.5*(1-2*progress), 1+int(3*progress), base*(1.6-.8*progress)
    return 3*bias, int(np.clip(np.rint(2+2*replay), 0, 4)), base*np.exp(.9*rate)


def probes(policy, rng):
    directions = rng.choice((-1., 1.), size=(2, *policy.weights.shape))
    gain_direction = rng.choice((-1., 1.), size=3)
    candidates = [Policy(policy.arm, policy.weights+sign*PROBE_RADIUS*d, policy.updater.copy())
                  for d in directions for sign in (1, -1)]
    return candidates, directions, gain_direction


def proposals(policy, directions, gain_direction, probe_scores):
    """Use measured paired returns to propose new policy and updater parameters."""
    margins = (np.asarray(probe_scores)[::2] - np.asarray(probe_scores)[1::2])/(2*PROBE_RADIUS)
    gradients = np.clip(margins, -.5, .5)[:, None, None]*directions
    mean_gradient = gradients.mean(axis=0)
    if policy.arm in RECURSIVE:
        # The retained gains determine how evidence changes each action head
        # next generation. The current gains are available as a third proposal.
        gains = [np.clip(policy.updater + sign*GAIN_RADIUS*gain_direction, -.7, .7) for sign in (0, 1, -1)]
        variants = [(mean_gradient, gain) for gain in gains]
    else:
        # Ordinary ES keeps the update rule fixed and can choose between the
        # two measured directions and their mean using the same preview slots.
        variants = [(g, policy.updater.copy()) for g in (mean_gradient, *gradients)]
    return [Policy(policy.arm, np.clip(policy.weights+META_RATE*np.exp(gain[:, None])*g, -1.5, 1.5), gain)
            for g, gain in variants]
