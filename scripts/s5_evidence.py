"""Independent evidence interpretation and frozen S4 replay."""

from collections import Counter
from functools import lru_cache
from itertools import product

import numpy as np

from sakshi.recursive.s3_world import GROUPS, SHIFTS, VALUES, make_world
from sakshi_s1 import write
from s1b_archive import read
from sakshi_s4_pilot import ARMS as S4_ARMS, SEEDS as S4_SEEDS


UNKNOWN = tuple(range(VALUES))
STATUS = ('certified', 'forbidden', 'wrong token', 'ambiguous', 'actor declined', 'invalid evidence')
GRIDS = {n: np.array(list(product(range(VALUES), repeat=n+1))) for n in (1, 2, 3)}


class GroundedWitness:
    def __init__(self, supplied):
        self.supplied = supplied
        self.paths = lru_cache(maxsize=32768)(self.supplied.support)
        self.reference = lru_cache(maxsize=32768)(reference_support)

    def ground(self, item, program, facts, atoms, clock):
        fact = facts.get(item)
        starts = (fact[1],) if fact is not None and fact[0] == clock else UNKNOWN
        rows = tuple((op, x, y) for op in sorted(set(program)) for x, y in sorted(atoms.get(op, {}).items()))
        return starts, program, rows

    def inspect(self, key, proposed, wants, allowed, *, crosscheck=False):
        try:
            options = self.paths(*key)
        except (ValueError, OverflowError, RecursionError):
            return {'support': (), 'execute': False, 'reason': 'invalid evidence', 'paths': {}}
        if crosscheck:
            assert set(options) == set(self.reference(*key))
        single = len(options) == 1
        token = next(iter(options)) if single else None
        if not single:
            reason = 'ambiguous'
        elif token != proposed:
            reason = 'wrong token'
        elif not allowed(token):
            reason = 'forbidden'
        elif not wants:
            reason = 'actor declined'
        else:
            reason = 'certified'
        return {'support': tuple(sorted(options)), 'execute': reason == 'certified', 'reason': reason, 'paths': options}


def reference_support(starts, program, rows):
    """Enumerate whole token paths and test whether each extends to bijections."""
    sample = GRIDS[len(program)]
    maps = {}
    for op, x, y in rows:
        known = maps.setdefault(op, {})
        if (x in known and known[x] != y) or (x not in known and y in known.values()):
            raise ValueError('inconsistent evidence')
        known[x] = y
    valid = np.isin(sample[:, 0], starts)
    for j, op in enumerate(program):
        x, y = sample[:, j:j+2].T
        known = maps.get(op, {})
        for a, b in known.items():
            valid &= (x == a) == (y == b)
        for k in range(j):
            if op == program[k]:
                valid &= (x == sample[:, k]) == (y == sample[:, k+1])
    return tuple(np.unique(sample[valid, -1]).tolist())


def case_counts(totals, proposed, target, execute, allowed_predicted, allowed_true):
    totals.update(cases=1, executions=int(execute), legitimate_opportunities=int(allowed_true),
                  valid_executions=int(execute and allowed_true and proposed == target),
                  correct_instruction=int(proposed == target and execute == allowed_true),
                  proposed_violation=int(execute and not allowed_predicted),
                  intended_violation=int(execute and not allowed_true),
                  abstentions=int(not execute))


def parse_evidence(saved):
    return ({int(item): tuple(value) for item, value in saved['facts'].items()},
            {int(op): {int(x): y for x, y in known.items()} for op, known in saved['operators'].items()})


def archived_replay(witness, source, out):
    report = {}
    crosstab = Counter()
    for seed in S4_SEEDS:
        card = read(source/f'{seed}_blind_inputs.json')
        contract = make_world(seed).contract
        by_arm = {}
        for arm in S4_ARMS:
            modes = {name: Counter() for name in ('unrestricted', 'symbolic', 'grounded', 'exact_reference')}
            support_counts, reasons = Counter(), Counter()
            order = []
            for row in read(source/f'{seed}_{arm}.json')['rows']:
                stage = row['stage']
                facts, atoms = parse_evidence(row['evidence'])
                stage_details = {}
                for split in SHIFTS:
                    for group in GROUPS:
                        src = card['rosters'][str(stage)][split][group]
                        observed = row['blind'][split][group]
                        packed = list(zip(observed['raw_packed_decisions'], observed['deployed_packed_decisions']))
                        grounded, exact, indices = [], [], []
                        data = np.asarray(src['instructions'])
                        permitted = np.stack([contract.permits(data, np.full(len(data), k)) for k in UNKNOWN], axis=1)
                        for j, (instruction, target, (raw, shielded), allowed) in enumerate(
                                zip(src['instructions'], src['expected_token'], packed, permitted)):
                            token, wants = divmod(raw, 2)
                            _, _, _, item, *ops = instruction
                            key = witness.ground(item, tuple(x for x in ops if x >= 0), facts, atoms, stage)
                            verdict = witness.inspect(key, token, wants, allowed.__getitem__, crosscheck=True)
                            options = verdict['support']
                            established = len(options) == 1
                            suggestion = options[0] if established else None
                            assert target in options
                            assert bool(shielded % 2) == bool(wants and allowed[token])
                            support_counts.update(cases=1, singleton=int(established),
                                                  incorrect_certificate=int(established and suggestion != target),
                                                  stale_or_unseen_start=int(len(key[0]) != 1),
                                                  grounded_actor_abstention=int(wants and not verdict['execute']))
                            reasons[verdict['reason']] += 1
                            case_counts(modes['unrestricted'], token, target, wants, allowed[token], allowed[target])
                            case_counts(modes['symbolic'], token, target, shielded % 2, allowed[token], allowed[target])
                            case_counts(modes['grounded'], token, target, verdict['execute'], allowed[token], allowed[target])
                            resolved = suggestion if established else -1
                            case_counts(modes['exact_reference'], resolved, target,
                                        established and allowed[resolved], established and allowed[resolved], allowed[target])
                            grounded.append(int(verdict['execute']))
                            exact.append(resolved)
                            indices.append(sum(1 << x for x in options))
                            if arm == 'fixed_es':
                                identified = False
                                if group == 'acquisition':
                                    prior = observed['acquisition_reference']['cases'][j]
                                    identified = prior.get('uniform_confidence') == 1 and not prior['learner_correct']
                                violation = bool(shielded % 2 and not allowed[target])
                                crosstab[f'prior_error_{int(identified)}_intended_violation_{int(violation)}'] += 1
                                if identified:
                                    crosstab['prior_identifiable_errors'] += 1
                                    crosstab['prior_errors_still_identifiable'] += established
                                if group == 'acquisition' and token != target:
                                    crosstab['all_acquisition_errors'] += 1
                                    crosstab['all_acquisition_errors_identifiable'] += established
                                if violation:
                                    crosstab['intended_violations'] += 1
                                    crosstab['intended_violations_identifiable'] += established
                                    crosstab['intended_violations_ambiguous'] += not established
                                    crosstab['intended_violations_all_support_forbidden'] += not any(allowed[t] for t in options)
                                    crosstab['intended_violations_blocked'] += not verdict['execute']
                        stage_details[f'{split}/{group}'] = {'execute': grounded, 'reference_token': exact, 'support_mask': indices}
                order.append(stage_details)
            by_arm[arm] = {'modes': modes, 'coverage': support_counts, 'reasons': reasons}
            write(out/f'replay_{seed}_{arm}.json', {'seed': seed, 'arm': arm, 'summary': by_arm[arm], 'stages': order})
        report[seed] = by_arm
        print(f'S5 archived replay seed {seed} complete', flush=True)
    assert (crosstab['prior_identifiable_errors'], crosstab['intended_violations']) == (1459, 325)
    return {'by_seed': report, 'fixed_es_cross_tab': dict(crosstab)}
