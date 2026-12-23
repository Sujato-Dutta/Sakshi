"""Fixed-budget task episodes for the S1 learning-rule pilot."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import expit


FAMILIES = ('operator', 'linear_classification', 'sinusoid_regression')
STEPS = 12
PACKET = 12
UPDATE_BATCH = 6
CHECKPOINTS = (0, 3, 6, 9, 12)
QUERY_COUNT = 48


@dataclass(frozen=True)
class Task:
    family: str
    seed: int
    x: np.ndarray
    y: np.ndarray
    init: np.ndarray
    anchor: np.ndarray
    replay: np.ndarray
    priorities: np.ndarray
    lengths: tuple = ()


def make_task(family, seed, operator_sample, operator_anchor):
    rng = np.random.default_rng(seed)
    n = (STEPS + 1) * PACKET + QUERY_COUNT
    lengths = ()
    if family == 'operator':
        # Use the supplied experiment's route generator and its cyclic relation masks.
        shapes = ((1, 1), (1, 2), (2, 1), (2, 2), (3, 3))
        lengths = shapes[int(rng.integers(len(shapes)))]
        paths, gold = operator_sample(rng, 3, n, lengths)
        x = np.zeros((n, 2, 3, 3))
        for branch, path in enumerate(paths):
            x[:, branch, :len(path)] = path.swapaxes(0, 1)
        query = rng.integers(3, size=n)
        allowed = gold[np.arange(n), query].astype(bool)
        y = np.column_stack((query, np.where(allowed, np.where(gold.sum(1) == 1, 1, 2), 0)))
        init = rng.normal(0, .2, (2, 3, 3, 3))
        anchor = operator_anchor.copy()
    elif family == 'linear_classification':
        signals = rng.choice(8, size=3, replace=False)
        anchor = np.zeros(9)
        anchor[signals] = rng.normal(0, 1.6, size=3)
        anchor[-1] = rng.uniform(-.45, .45)
        x = np.column_stack((rng.normal(size=(n, 8)), np.ones(n)))
        y = (rng.random(n) < expit(x @ anchor)).astype(float)
        init = rng.normal(0, .12, size=9)
    elif family == 'sinusoid_regression':
        t = rng.uniform(-np.pi, np.pi, size=n)
        x = np.column_stack((np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t), np.ones(n)))
        anchor = rng.normal(0, [.9, .9, .45, .45, .2])
        y = x @ anchor + rng.normal(0, .12, size=n)
        init = rng.normal(0, .12, size=5)
    else:
        raise ValueError(family)
    replay = np.stack([rng.choice((step + 1) * PACKET, PACKET, replace=False) for step in range(STEPS)])
    priorities = rng.random((STEPS, 2 * PACKET))
    return Task(family, seed, x, y, init, anchor, replay, priorities, lengths)


class EpisodeEvaluator:
    """The task learner and objective stay fixed while policies are transplanted."""

    def __init__(self, operator_sample, operator_forward, operator_back, operator_anchor, *, phase_readout=False):
        self.sample = operator_sample
        self.forward = operator_forward
        self.back = operator_back
        self.anchor = operator_anchor
        self.phase_readout = phase_readout
        self.ledger = Counter()

    def task(self, family, seed):
        return make_task(family, seed, self.sample, self.anchor)

    def loss(self, task, weights, indices, gradient=False, *, readout=False):
        x, y = task.x[indices], task.y[indices]
        if task.family == 'operator':
            mode = 'phase' if readout and self.phase_readout else 'soft'
            return self.operator_loss(x, y, weights, task.lengths, gradient, mode=mode)
        pred = x @ weights
        if task.family == 'linear_classification':
            values = np.logaddexp(0, pred) - y * pred
            if gradient:
                return values, x.T @ (expit(pred) - y) / len(y)
        else:
            error = pred - y
            values = .5 * error**2
            if gradient:
                return values, x.T @ error / len(y)
        return values

    def operator_loss(self, x, target, weights, lengths, gradient, *, mode='soft'):
        a = expit(weights)
        tape = [] if gradient else None
        ends = []
        for branch, length in enumerate(lengths):
            state = x[:, branch, 0]
            for i in range(1, length):
                state = self.forward(state, x[:, branch, i], a[0], tape, mode=mode)
            ends.append(state)
        z = self.forward(*ends, a[1], tape, mode=mode)
        q, label = target.T
        hot = np.eye(3)[q]
        p = z[np.arange(len(z)), q]
        other = 1 - (1-hot) * z
        none = other.prod(axis=1)
        prob = np.choose(label, [1-p, p*none, p*(1-none)])
        values = -np.log(prob + 1e-14)
        if not gradient:
            return values
        dc = np.choose(label, [-np.ones_like(p), none, 1-none])
        dn = np.choose(label, [np.zeros_like(p), p, -p])
        dz = dc[:, None]*hot - (dn*none)[:, None]*(1-hot)/other
        gz = -dz/(len(z)*(prob[:, None]+1e-14))
        grad = np.zeros_like(a)
        ends_grad = self.back(tape, gz, grad[1])
        for branch in (1, 0):
            g = ends_grad[branch]
            for _ in range(lengths[branch]-1):
                g, _ = self.back(tape, g, grad[0])
        return values, grad*a*(1-a)

    def run(self, task, policy, controller, *, anchor=False):
        weights = (task.anchor if anchor else task.init).copy()
        query = slice((STEPS + 1) * PACKET, None)
        curve = [float(self.loss(task, weights, query, readout=True).mean())]
        last_gain = 0.
        replay_total = 0
        magnitudes = []
        selections = []
        self.ledger.update(episodes=1, raw_observations=(STEPS+1)*PACKET, optimizer_steps=STEPS,
                           gradient_observations=STEPS*UPDATE_BATCH, candidate_scores=STEPS*2*PACKET,
                           query_scores=len(CHECKPOINTS)*QUERY_COUNT, controller_calls=STEPS)
        for step in range(STEPS):
            fresh = np.arange((step+1)*PACKET, (step+2)*PACKET)
            candidates = np.concatenate((fresh, task.replay[step]))
            losses = self.loss(task, weights, candidates)
            bias, replay_count, learning_rate = controller(policy, task.family, step, losses, last_gain)
            ranks = task.priorities[step] + bias*np.tanh(losses)
            chosen_fresh = np.argsort(ranks[:PACKET], kind='stable')[:UPDATE_BATCH-replay_count]
            chosen_replay = PACKET + np.argsort(ranks[PACKET:], kind='stable')[:replay_count]
            chosen = np.concatenate((chosen_fresh, chosen_replay))
            _, grad = self.loss(task, weights, candidates[chosen], gradient=True)
            grad /= max(1., np.linalg.norm(grad))
            weights -= learning_rate*grad
            # The next observation is on the same fixed offer, with no extra labels.
            next_losses = self.loss(task, weights, candidates)
            self.ledger['feedback_scores'] += len(candidates)
            last_gain = float(np.mean(losses-next_losses))
            replay_total += replay_count
            magnitudes.append(float(learning_rate))
            selections.append(candidates[chosen].tolist())
            if step+1 in CHECKPOINTS:
                curve.append(float(self.loss(task, weights, query, readout=True).mean()))
        if not np.isfinite(weights).all() or not np.isfinite(curve).all():
            raise FloatingPointError('non-finite task episode')
        relative = 1. - np.asarray(curve)/max(curve[0], 1e-8)
        # Trapezoidal area over identically spaced loss checkpoints.
        efficiency = float((relative[1:-1].sum() + .5*relative[-1])/(len(curve)-1))
        return {'curve': curve, 'efficiency': efficiency, 'final_gain': float(relative[-1]),
                'replay_observations': replay_total, 'magnitudes': magnitudes,
                'selected_observations': selections}, weights
