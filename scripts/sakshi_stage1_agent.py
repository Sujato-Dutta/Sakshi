"""Policies for the train-only AdaExploreBench qualification.

The policy process receives numeric public observations through a bounded RPC.
It never imports the benchmark runtime or reads the release dataset.
"""
from dataclasses import dataclass
from itertools import combinations, product
import sys
from time import perf_counter_ns, process_time_ns

import numpy as np


ANCHORS = np.array([-.75, -.25, .25, .75])
DIRECTIONS = np.array(list(product((-1, 1), repeat=3)))
POSITIONS = np.array(list(combinations(range(8), 3)))
EDITOR_WIDTH = 5
PRIOR = np.array([1., .6, .35, .4, .3])
ARMS = ("ridge", "greedy_ig", "bayesian_cp", "meta", "frozen", "recursive")
PROBES = 8


def probe_targets(utilities):
    """Estimate the latent continuous score using the public utility link."""
    i, j = np.argsort(utilities, axis=1)[:, -2:].T
    p = np.maximum((3 * utilities + 1) / 4, 1e-6)
    rows = np.arange(len(p))
    slopes = 16 * (ANCHORS[j] - ANCHORS[i])
    return np.clip((np.log(p[rows, j] / p[rows, i]) / slopes
                    + (ANCHORS[i] + ANCHORS[j]) / 2), -1, 1)


def symbolic_basis(x):
    axes = x[:, POSITIONS][:, :, None, :] * DIRECTIONS[None, None, :, :]
    additive = axes.mean(axis=-1)
    low = axes.min(axis=-1)
    high = axes.max(axis=-1)
    lexicographic = np.where(abs(axes[..., 0]) > .24, axes[..., 0],
                             np.where(abs(axes[..., 1]) > .24, axes[..., 1], axes[..., 2]))
    return np.concatenate([item.reshape(len(x), -1) for item in
                           (additive, low, high, lexicographic)], axis=1)


def ridge(x, y, penalty):
    k = x.shape[1]
    return np.linalg.solve(x.T @ x + np.eye(k) * penalty, x.T @ y)


@dataclass(frozen=True)
class Observation:
    observation_id: int
    window: int
    version: int
    x: tuple
    score: float


class Policy:
    def __init__(self, arm, seed, editor, log_development):
        self.arm = arm
        self.rng = np.random.default_rng(seed)
        self.weights = PRIOR.copy() + self.rng.normal(0, .025, EDITOR_WIDTH)
        self.hidden = self.rng.normal(0, .9, (9, 16))
        self.editor = np.asarray(editor, dtype=float)
        self.learned = arm in ("frozen", "recursive", "recipient_initial", "recipient_evolved",
                               "recipient_frozen")
        if arm == "meta":
            self.weights = self.editor.copy()
        self.symbolic = arm not in ("ridge", "meta")
        self.drift = arm not in ("ridge", "greedy_ig", "meta")
        self.hybrid = self.learned
        self.archive = []
        self.versions = []
        self.version = 0
        self.window = 0
        self.drift_probability = 0.
        self.log_development = log_development
        self.proc_log = []
        self.update_count = 0

    def design(self, x):
        z = np.column_stack((np.ones(len(x)), x))
        if self.hybrid:
            return np.column_stack((z, np.tanh(z @ self.hidden) * .5))
        return z

    def fit(self):
        active = [entry for entry in self.archive if entry.version == self.version]
        self.support = tuple(entry.observation_id for entry in active)
        if not active:
            self.x = np.empty((0, 8))
            return
        self.x = np.array([entry.x for entry in active])
        self.y = np.array([entry.score for entry in active])
        z = self.design(self.x)
        self.linear = ridge(z, self.y, .45)
        self.precision_inverse = np.linalg.inv(z.T @ z + np.eye(z.shape[1]) * .45)
        if self.symbolic:
            bank = symbolic_basis(self.x)
            centered = bank - bank.mean(axis=0)
            dy = self.y - self.y.mean()
            slope = np.maximum(0, centered.T @ dy / (.12 + (centered ** 2).sum(axis=0)))
            offset = self.y.mean() - slope * bank.mean(axis=0)
            error = np.square(np.clip(bank * slope + offset, -1, 1) - self.y[:, None]).sum(axis=0)
            chosen = np.argsort(error, kind="stable")[:32]
            logp = -(error[chosen] - error[chosen[0]]) / .18
            probability = np.exp(logp)
            self.posterior = (chosen, slope[chosen], offset[chosen], probability / probability.sum())

    def predict(self, x):
        if not len(self.x):
            return np.zeros(len(x)), np.ones(len(x)), np.ones(len(x))
        z = self.design(x)
        linear = np.clip(z @ self.linear, -1, 1)
        leverage = np.sqrt(np.maximum(0, (z @ self.precision_inverse * z).sum(axis=1)))
        if not self.symbolic:
            return linear, leverage, leverage
        indexes, slope, offset, p = self.posterior
        bank = np.clip(symbolic_basis(x)[:, indexes] * slope + offset, -1, 1)
        mean = bank @ p
        disagreement = np.sqrt(np.maximum(0, (bank ** 2) @ p - mean ** 2))
        mix = .64 if self.hybrid else .82
        return mix * mean + (1 - mix) * linear, disagreement, leverage

    def select(self, candidates, sentinel):
        self.fit()
        prediction, disagreement, leverage = self.predict(candidates)
        if len(self.x):
            novelty = np.sqrt(((candidates[:, None] - self.x) ** 2).sum(axis=2).min(axis=1))
        else:
            novelty = np.linalg.norm(candidates, axis=1)
        boundary = 1 - np.abs(prediction[:, None] - [-.5, 0., .5]).min(axis=1) * 2
        features = np.column_stack((disagreement, leverage, novelty, boundary,
                                    disagreement * boundary))
        score = features @ self.weights
        if self.arm == "ridge":
            score = self.rng.random(len(candidates))
        if self.arm == "greedy_ig":
            score = np.log1p(disagreement ** 2 / .05) + .15 * leverage
        if self.arm == "bayesian_cp":
            score = np.log1p(disagreement ** 2 / .05) + .25 * leverage + .12 * novelty
        if self.log_development:
            score = score + self.rng.gumbel(0., .3, len(score))
        selected = list(sentinel)
        selection_score = score.copy()
        selection_score[selected] = -np.inf
        while len(selected) < PROBES:
            choice = int(np.argmax(selection_score))
            selected.append(choice)
            separation = np.sqrt(((candidates - candidates[choice]) ** 2).sum(axis=1))
            selection_score -= .45 * np.exp(-2 * separation)
            selection_score[choice] = -np.inf
        self.selected_features = features[selected]
        self.selected_prediction = prediction[selected]
        self.features_center = features.mean(axis=0)
        return selected

    def observe(self, coordinates, utilities):
        scores = probe_targets(utilities)
        n = len(self.archive)
        reason = None
        if self.window and self.drift:
            previous = self.sentinel_scores
            residual = np.abs(scores[:len(previous)] - previous)
            log_ratio = (np.square(residual) * (.04 ** -2 - .4 ** -2) / 2
                         + np.log(.04 / .4)).sum()
            log_odds = np.clip(np.log(.08 / .92) + log_ratio, -50, 50)
            self.drift_probability = float(1 / (1 + np.exp(-log_odds)))
            if self.drift_probability > .99:
                self.version += 1
                reason = (self.window, self.version, self.drift_probability, self.support)
                self.versions.append(reason)
        self.sentinel_scores = scores[:2].copy()
        for i, (x, y) in enumerate(zip(coordinates, scores, strict=True)):
            self.archive.append(Observation(n + i, self.window, self.version, tuple(x), float(y)))
        self.fit()
        return reason

    def act(self, x):
        prediction = self.predict(x)[0]
        choices = np.abs(prediction[:, None] - ANCHORS).argmin(axis=1)
        # The reasoner makes an explicit bid. Permission is checked by the broker.
        return [(int(value), True) for value in choices]

    def learn(self, utility):
        self.window += 1
        surprise = np.minimum(1, np.abs(self.selected_prediction - np.array(
            [item.score for item in self.archive[-PROBES:]])))
        features = self.selected_features - self.features_center
        gradient = (features[2:].T @ (surprise[2:] - surprise[2:].mean())) / (PROBES - 2)
        if self.log_development:
            self.proc_log.append((gradient.tolist(), float(utility), features[2:].tolist(),
                                  surprise[2:].tolist()))
        if self.learned:
            self.weights = np.clip(self.weights + self.editor * gradient, -.5, 3.)
            self.update_count += 1
        return self.weights.tolist()

    def snapshot(self):
        return {"procedure": self.weights.tolist(), "updates": self.update_count,
                "version_count": self.version + 1, "revisions": self.versions,
                "evidence": [entry.__dict__ for entry in self.archive],
                "active_dependencies": self.support}


def forbid_private_access(event, _args):
    if event in {"open", "os.listdir", "os.scandir", "os.system", "os.exec", "os.posix_spawn",
                 "subprocess.Popen", "ctypes.dlopen"} or event.startswith("socket."):
        raise PermissionError(f"Policy sandbox denied {event}")


def worker(connection):
    # Initialize NumPy's solver/RNG before restricting file access on both OSes.
    np.linalg.solve(np.eye(2), np.ones(2))
    np.random.default_rng(1)
    sys.addaudithook(forbid_private_access)
    policy = None
    methods = ("select", "observe", "act", "learn", "snapshot")
    while True:
        command, args = connection.recv()
        if command == "stop":
            return
        start = perf_counter_ns()
        cpu = process_time_ns()
        try:
            if command == "start":
                policy = Policy(*args)
                value = None
            elif command in methods:
                value = getattr(policy, command)(*args)
            elif command == "development_log":
                value = policy.proc_log
            elif command == "self_test":
                try:
                    with open(args[0], "rb"):
                        value = False
                except PermissionError:
                    value = True
            else:
                raise ValueError(f"Unknown policy command {command}")
            connection.send((value, perf_counter_ns() - start, process_time_ns() - cpu, None))
        except Exception as exc:
            connection.send((None, 0, 0, f"{type(exc).__name__}: {exc}"))
