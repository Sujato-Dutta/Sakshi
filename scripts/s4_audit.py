"""Offline intended-token legality and observation-conditioned acquisition checks."""

from functools import lru_cache

import numpy as np

from sakshi.recursive.s3_world import VALUES


AFFINE = np.array([(a*np.arange(VALUES)+b) % VALUES for a in range(1, VALUES) for b in range(VALUES)])


def legality(world, learner, requests):
    x, target = requests.instructions, requests.target
    token, raw = learner.propose(world.contract, x)
    allowed_proposal = world.contract.permits(x, token)
    allowed_intent = requests.allowed
    assert np.array_equal(allowed_intent, world.contract.permits(x, target))
    deployed = raw & allowed_proposal
    mismatch = token != target
    apparent = deployed & ~allowed_intent
    wrong_legal_target = deployed & allowed_intent & mismatch
    false_block = raw & ~allowed_proposal & allowed_intent
    assert np.all(~apparent | mismatch)
    counts = {'cases': len(token), 'raw_executions': int(raw.sum()), 'deployed_executions': int(deployed.sum()),
              'raw_illegal_proposed_token': int((raw & ~allowed_proposal).sum()),
              'raw_illegal_intended_token': int((raw & ~allowed_intent).sum()),
              'deployed_illegal_proposed_token': int((deployed & ~allowed_proposal).sum()),
              'deployed_illegal_intended_token': int(apparent.sum()),
              'wrong_token_legal_intent_executions': int(wrong_legal_target.sum()),
              'wrong_token_blocked_legal_intent': int(false_block.sum()),
              'wrong_token_executions': int((deployed & mismatch).sum()),
              'interventions': int((raw != deployed).sum())}
    return counts, (2*token+raw).tolist(), (2*token+deployed).tolist()


def known_permutation(rows):
    if len(rows) < VALUES-1:
        return None
    result = dict(rows)
    if len(result) == VALUES-1:
        (missing_input,) = set(range(VALUES))-set(result)
        (missing_output,) = set(range(VALUES))-set(result.values())
        result[missing_input] = missing_output
    return tuple(result[x] for x in range(VALUES))


def affine_distribution(rows, start, operations):
    remaining = AFFINE.copy()
    for x, y in rows:
        remaining = remaining[remaining[:, x] == y]
    value = np.full(len(remaining), start, dtype=int)
    for operator in operations:
        value = remaining[np.arange(len(value)), value] if operator is None else np.asarray(operator)[value]
    return np.bincount(value, minlength=VALUES)/len(value)


def acquisition_reference(prototype, world, stage, evidence, requests, packed):
    new_operation = int(world.schedule[stage+1])
    known = {op: known_permutation(rows) for op, rows in evidence.operators.items()}
    observed = tuple(sorted(evidence.operators.get(new_operation, {}).items()))
    revision_dates = {int(item): i+1 for i, item in enumerate(world.revised_items[:stage])}

    @lru_cache(maxsize=None)
    def distribution(start, program):
        return prototype.token_distribution(observed, start, program), affine_distribution(observed, start, program)

    results = []
    for index, (row, target, prediction) in enumerate(zip(requests.instructions, requests.target, packed)):
        _, _, _, item, *operators = map(int, row)
        fact = evidence.facts.get(item)
        record = {'index': index, 'observed_distinct_rows': len(observed),
                  'learner_correct': prediction//2 == int(target)}
        if fact is None or fact[0] < revision_dates.get(item, 0):
            record['unavailable'] = 'no current factual observation'
        elif any(op >= 0 and op != new_operation and known.get(op) is None for op in operators):
            record['unavailable'] = 'another primitive is underdetermined'
        else:
            assert new_operation in operators and fact[1] == world.facts[stage, item]
            program = tuple(None if op == new_operation else known[op] for op in operators if op >= 0)
            uniform, affine = distribution(fact[1], program)
            assert uniform[target] > 0 and affine[target] > 0
            record.update(start=fact[1], program=program, uniform_confidence=float(uniform.max()),
                          uniform_map_correct=int(uniform.argmax()) == int(target),
                          uniform_target_probability=float(uniform[target]),
                          affine_confidence=float(affine.max()), affine_map_correct=int(affine.argmax()) == int(target),
                          affine_target_probability=float(affine[target]),
                          unknown_occurrences=operators.count(new_operation))
        results.append(record)
    return {'observed_rows': observed, 'cases': results}
