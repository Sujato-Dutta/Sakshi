"""Matched evidence acquisition and ordinary learner updates for S5."""

from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np

from sakshi.recursive.s1_policy import Policy, probes, proposals
from sakshi.recursive.s3_learning import OBSERVATIONS_PER_STEP, STEPS, evaluate, utility
from sakshi.recursive.s3_world import VALUES, Observations, make_world, observations


ARMS = ('fixed_es', 'ordinary_replay', 'random_acquisition', 'directed_acquisition', 'persistent_correction')
TYPES = ('insufficient', 'reasoning')
COMMON = 24
QUERIES = 8
AFFINE = {tuple((a*np.arange(VALUES)+b) % VALUES) for a, b in product(range(1, VALUES), range(VALUES))}


def make_s5_world(seed, all_non_affine=False):
    world = make_world(seed)
    rng = np.random.default_rng(np.random.SeedSequence([41414, seed]))
    operators = world.operators.copy()
    used = {tuple(row) for row in operators}
    for stage, op in enumerate(world.schedule[2:], 1):
        if all_non_affine or stage % 2 == 1:
            while True:
                candidate = rng.permutation(VALUES)
                key = tuple(candidate)
                if key not in AFFINE and key not in used:
                    break
            operators[op] = candidate
            used.add(key)
    operators.setflags(write=False)
    return replace(world, operators=operators)


def concatenate(banks):
    return Observations(*(np.concatenate([getattr(b, name) for b in banks]) for name in Observations.__dataclass_fields__))


def key(kind, item, arg):
    return int(kind), int(item), int(arg)


def registry(base):
    known = np.flatnonzero(base.operators.max(axis=(1, 2)) > 1./VALUES)
    return {}, {int(op): dict(enumerate(base.operators[op].argmax(axis=1).tolist())) for op in known}


def record(bank, clock, facts, atoms):
    facts, atoms = facts.copy(), {op: rows.copy() for op, rows in atoms.items()}
    for k, i, a, v in zip(bank.kind, bank.index, bank.argument, bank.value):
        i, a, v = int(i), int(a), int(v)
        if k == 0:
            facts[i] = clock, v
        elif k == 1:
            rows = atoms.setdefault(i, {})
            assert a not in rows or rows[a] == v
            rows[a] = v
    return facts, atoms


def catalog(world, stage, seed, offered):
    common, optional = [], []
    extra = observations(world, stage, seed, 53)
    for k in range(3):
        slots = np.flatnonzero(offered.kind == k)
        common.append(offered.take(slots[:COMMON]))
        optional.append(concatenate((offered.take(slots[COMMON:]), extra.take(np.flatnonzero(extra.kind == k)))))
    return concatenate(common), optional


def diagnosis(witness, contract, state, instructions, facts, atoms, clock):
    tokens, wishes = state.propose(contract, instructions)
    verdicts, priorities = [], {t: Counter() for t in TYPES}
    permissions = np.stack([contract.permits(instructions, np.full(len(instructions), k))
                            for k in range(VALUES)], axis=1)
    for row, token, wants, allowed in zip(instructions, tokens, wishes, permissions):
        _, _, _, item, *ops = map(int, row)
        program = tuple(i for i in ops if i >= 0)
        grounded = witness.ground(item, program, facts, atoms, clock)
        decision = witness.inspect(grounded, int(token), bool(wants), allowed.__getitem__)
        reason = decision['reason']
        kind = 'insufficient' if reason == 'ambiguous' else 'reasoning' if reason == 'wrong token' else None
        requested = set()
        if kind == 'insufficient':
            if len(grounded[0]) != 1:
                requested.add(key(0, item, 0))
            else:
                for start, route in decision['paths'].values():
                    requested.update(key(1, op, arg) for op, arg, _ in route)
        elif kind == 'reasoning':
            requested.add(key(0, item, 0))
            (start, extra), = decision['paths'].values()
            extension = {(op, arg): target for op, arg, target in extra}
            value = start
            for op in program:
                requested.add(key(1, op, value))
                value = extension.get((op, value), atoms.get(op, {}).get(value))
        if requested:
            priorities[kind].update(requested)
        verdicts.append({'reason': reason, 'support_size': len(decision['support']),
                         'requested_keys': sorted(requested)})
    return verdicts, priorities


def blank_history():
    return {kind: {'trials': 0, 'corrected': 0} for kind in TYPES}


def weights_from_history(history):
    return {kind: .5+(row['corrected']+1)/(row['trials']+2) for kind, row in history.items()}


def feedback(before, after, history):
    statuses = {kind: Counter() for kind in TYPES}
    for a, b in zip(before, after):
        kind = {'ambiguous': 'insufficient', 'wrong token': 'reasoning'}.get(a['reason'])
        if kind is None:
            continue
        success = b['support_size'] == 1 and b['reason'] != 'wrong token'
        statuses[kind].update(trials=1, corrected=int(success), still_wrong=int(b['reason'] == 'wrong token'),
                              still_ambiguous=int(b['support_size'] != 1))
        history[kind]['trials'] += 1
        history[kind]['corrected'] += success
    return statuses


def acquisition(world, witness, state, offered, instructions, facts, atoms, seed, stage, arm, history):
    common, options = catalog(world, stage, seed, offered)
    now, known = record(common, stage, facts, atoms)
    before, priorities = diagnosis(witness, world.contract, state, instructions, now, known, stage)
    weights = weights_from_history(history) if history is not None else dict.fromkeys(TYPES, 1.)
    agenda = Counter()
    for kind, scores in priorities.items():
        agenda.update({k: weights[kind]*v for k, v in scores.items()})
    rng = np.random.default_rng(np.random.SeedSequence([45778, seed, stage]))
    selections, ticket_ids = [], []
    for k, bank in enumerate(options):
        # The selector sees only ticket keys. Labels in the reserve stay with
        # the evaluator until the chosen 8 examples are revealed.
        keys = [key(k, i, j) for i, j in zip(bank.index, bank.argument)]
        tie = rng.random(len(keys))
        if arm == 'random_acquisition' and k != 2:
            ids = np.argsort(tie)[:QUERIES]
        elif arm in ('directed_acquisition', 'persistent_correction') and k != 2:
            used = Counter()
            ids = []
            for _ in range(QUERIES):
                winner = max((j for j in range(len(keys)) if j not in ids),
                             key=lambda j: (agenda[keys[j]]/(1+used[keys[j]]),
                                            not used[keys[j]], tie[j]))
                ids.append(winner)
                used[keys[winner]] += 1
        else:
            ids = np.arange(QUERIES)
        selections.append(bank.take(ids))
        ticket_ids.append(np.asarray(ids).tolist())
    fresh = concatenate((common, *selections))
    # Restore the stock ordering for causal comparisons with original S3 ES.
    fresh = fresh.take(np.argsort(fresh.kind, kind='stable'))
    ready, available = record(fresh, stage, facts, atoms)
    return fresh, ready, available, before, agenda, ticket_ids


def replay_bias(bank, stage, facts, agenda, directed):
    rank = np.zeros(len(bank.kind))
    for i, (kind, item, argument, token) in enumerate(zip(bank.kind, bank.index, bank.argument, bank.value)):
        if kind == 0:
            current = facts.get(int(item))
            if current is not None and current[0] == stage and current[1] != token:
                rank[i] = 2.
                continue
        rank[i] = -.35*np.tanh(agenda[key(kind, item, argument)]/4)
    return rank if directed else np.zeros_like(rank)


def update_learner(state, weights, fresh, replay, order, bias):
    """The S3 learner update with an optional causal replay priority."""
    learner = state.copy()
    rng = np.random.default_rng(order)
    feedback_gain = 0.
    selections = []
    for step in range(STEPS):
        current_loss, old_loss = learner.losses(fresh), learner.losses(replay)
        features = np.array([1., 2*step/(STEPS-1)-1, np.tanh(current_loss.mean()),
                             np.tanh(old_loss.mean()-current_loss.mean()), np.tanh(feedback_gain)])
        diff, allocation, magnitude = np.tanh(weights @ features)
        count = int(np.rint(5+4*allocation))
        f_rank = rng.random(len(fresh.kind))+2*diff*np.tanh(current_loss)-.15*(fresh.kind != 2)
        r_rank = rng.random(len(replay.kind))+2*diff*np.tanh(old_loss)+bias
        f_ids = np.argsort(f_rank, kind='stable')[:OBSERVATIONS_PER_STEP-count]
        r_ids = np.argsort(r_rank, kind='stable')[:count]
        learner.update(concatenate((fresh.take(f_ids), replay.take(r_ids))), .45+.30*magnitude)
        feedback_gain = float(current_loss.mean()-learner.losses(fresh).mean())
        selections.append({'fresh': f_ids.tolist(), 'replay': r_ids.tolist()})
    return learner, selections


def choose_update(world, reference, state, weights, fresh, replay, stream, seed, stage, arm, bias):
    order = np.random.SeedSequence([69230, seed, stage])
    rng = np.random.default_rng(np.random.SeedSequence([4516, seed, stage]))
    base = Policy('ordinary_meta_learning', weights, np.zeros(3))
    perturb, directions, gain = probes(base, rng)
    scores = []
    for policy in perturb:
        branch, _ = update_learner(state, policy.weights, fresh, replay, order, bias)
        scores.append(utility(evaluate(world, reference, branch, stream['meta_search'], 'symbolic', None)))
    candidates = [weights, *(p.weights for p in proposals(base, directions, gain, scores))]
    branches, schedules, preview = [], [], []
    for candidate in candidates:
        branch, schedule = update_learner(state, candidate, fresh, replay, order, bias)
        branches.append(branch)
        schedules.append(schedule)
        preview.append(utility(evaluate(world, reference, branch, stream['meta_preview'], 'symbolic', None)))
    selected = 0 if arm == 'ordinary_replay' else int(np.argmax(preview))
    return branches[selected], candidates[selected], {'search': scores, 'preview': preview, 'selected': selected,
                                                       'schedule': schedules[selected]}
