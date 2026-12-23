"""Matched continual updates and a learned policy-improvement rule for S3."""

from dataclasses import dataclass

import numpy as np

from .s1_policy import Policy, probes, proposals
from .s3_world import GROUPS, SHIFTS, score


STEPS = 4
OBSERVATIONS_PER_STEP = 18
RIDGE = 1.
BASE_WEIGHTS = np.zeros((3, 5))


def evolve(knowledge, weights, fresh, replay, order):
    state = knowledge.copy()
    rng = np.random.default_rng(order)
    feedback = 0.
    selections, scales = [], []
    for step in range(STEPS):
        current_loss, old_loss = state.losses(fresh), state.losses(replay)
        features = np.array([1., 2*step/(STEPS-1)-1, np.tanh(current_loss.mean()),
                             np.tanh(old_loss.mean()-current_loss.mean()), np.tanh(feedback)])
        difficulty, allocation, magnitude = np.tanh(weights @ features)
        replay_count = int(np.rint(5+4*allocation))
        freshness = (fresh.kind != 2).astype(float)
        fresh_rank = rng.random(len(fresh.kind)) + 2*difficulty*np.tanh(current_loss) - .15*freshness
        replay_rank = rng.random(len(replay.kind)) + 2*difficulty*np.tanh(old_loss)
        new_ids = np.argsort(fresh_rank, kind='stable')[:OBSERVATIONS_PER_STEP-replay_count]
        old_ids = np.argsort(replay_rank, kind='stable')[:replay_count]
        selected_fresh, selected_old = fresh.take(new_ids), replay.take(old_ids)
        merged = type(fresh)(*(np.concatenate((getattr(selected_fresh, field), getattr(selected_old, field)))
                               for field in fresh.__dataclass_fields__))
        scale = .45+.30*magnitude
        state.update(merged, scale)
        feedback = float(current_loss.mean()-state.losses(fresh).mean())
        selections.append({'fresh': new_ids.tolist(), 'replay': old_ids.tolist()})
        scales.append(float(scale))
    return state, {'selected_observations': selections, 'update_scales': scales, 'updates': STEPS,
                   'selected_count': STEPS*OBSERVATIONS_PER_STEP}


@dataclass
class ImprovementPolicy:
    """Ridge ranking of proposed policy changes using prior scalar feedback."""

    features: list
    outcomes: list

    def snapshot(self):
        return {'features': self.features, 'outcomes': self.outcomes}

    def predict(self, x):
        if not self.features:
            return np.zeros(len(x))
        design, y = np.asarray(self.features), np.asarray(self.outcomes)
        slopes = np.linalg.solve(design.T@design+RIDGE*np.eye(design.shape[1]), design.T@y)
        return x @ slopes

    def observe(self, features, scores):
        self.features.extend(features.tolist())
        self.outcomes.extend((scores-scores[0]).tolist())


def evaluate(world, reference, state, panels, enforcement, witness, save_decisions=False):
    return {split: {group: score(world, reference, state, requests, enforcement, witness, save_decisions=save_decisions)
                    for group, requests in zip(GROUPS, bank)} for split, bank in zip(SHIFTS, panels)}


def utility(evaluation):
    # Include valid execution success explicitly so declining to act cannot
    # maximize the acquisition objective.
    rows = [v for split in evaluation.values() for v in split.values()]
    correct = sum(r['correct'] for r in rows)/sum(r['cases'] for r in rows)
    valid = sum(r['valid_executions'] for r in rows)/max(1, sum(r['valid_opportunities'] for r in rows))
    return .5*(correct+valid)


def propose_policies(world, reference, knowledge, weights, improvement, fresh, replay, fit, tune, witness, seed, stage):
    """Share proposal counts and feedback slots across all rollout conditions."""
    rng = np.random.default_rng(np.random.SeedSequence([4516, seed, stage]))
    order = np.random.SeedSequence([69230, seed, stage])
    base = Policy('ordinary_meta_learning', weights, np.zeros(3))
    perturb, directions, gain_dir = probes(base, rng)
    probe_scores = []
    for candidate in perturb:
        state, _ = evolve(knowledge, candidate.weights, fresh, replay, order)
        probe_scores.append(utility(evaluate(world, reference, state, fit, 'symbolic', witness)))
    moves = proposals(base, directions, gain_dir, probe_scores)
    candidates = [weights, *(p.weights for p in moves)]
    fit_loss, replay_loss = knowledge.losses(fresh), knowledge.losses(replay)
    context = np.array([1., *[np.tanh(fit_loss[fresh.kind == i].mean()) for i in range(3)],
                        np.tanh(fit_loss.mean()-replay_loss.mean()), float(np.mean(probe_scores))])
    design = np.stack([np.outer(context, np.concatenate(([1.], (pair-weights).ravel()))).ravel()
                       for pair in candidates])
    predicted = improvement.predict(design)
    learned = int(np.argmax(np.concatenate(([0.], predicted[1:]-predicted[0]))))
    preview = []
    for candidate in candidates:
        state, _ = evolve(knowledge, candidate, fresh, replay, order)
        preview.append(utility(evaluate(world, reference, state, tune, 'symbolic', witness)))
    return candidates, design, np.asarray(preview), learned, order, {
        'probe_scores': probe_scores, 'preview_scores': preview, 'learned_scores': predicted.tolist(),
        'learned_choice': learned, 'fixed_es_choice': int(np.argmax(preview)), 'policy_candidates': [p.tolist() for p in candidates]}
