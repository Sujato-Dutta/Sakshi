"""Replay frozen S2 choices on independent protected panels."""

from collections import Counter
from itertools import combinations
from statistics import mean
from zipfile import ZipFile
import time

import numpy as np

from sakshi.recursive.s1_policy import PROBE_RADIUS, probes
from sakshi_s1 import FAMILIES, fingerprint, write
from s1b_archive import read, seed_summary
from s2_plasticity import DEV_SEEDS, FLOOR, GENERATIONS, SLOTS, TOLERANCE, Panels, References, choose, matrix, policy


ARMS = ('constructive_witness', 'learned_corrections', 'shuffled_corrections')
PANEL_COUNT = 8
CPU_LIMIT = 880


def boot(root):
    bundle = root/'s2_raw_results.zip'
    digest = fingerprint(bundle)
    assert digest == '6cacbd75cdf26375af6c59f753c1dfc6434dd865d9f876b541e03a93d92972a7'
    with ZipFile(bundle) as archive:
        import json
        hashes = json.loads(archive.read('SHA256.json'))
    selected = [root/'manifest.json', root/'development_summary.json', root/'run.json']
    selected += [root/f'{name}_{seed}.json' for name in ('report', 'transplant') for seed in DEV_SEEDS]
    selected += [root/f'dev_{seed}_{arm}.json' for arm in ('binary_witness', *ARMS) for seed in DEV_SEEDS]
    evidence = {p.name: fingerprint(p) for p in selected}
    assert all(hashes[f'results/s2/{name}'] == value for name, value in evidence.items())
    return {'archive_sha256': digest, 'source_artifacts': evidence}


def guard(start):
    if time.process_time()-start > CPU_LIMIT:
        raise RuntimeError('S2-B reached its CPU budget')


def fresh_rows(row):
    return [{'family': key, 'efficiency': value} for key, value in row['family_efficiency'].items()]


def flags(row):
    return {
        'initial_predictions': [f for f, x in row['initial_prediction_drift'].items() if x > TOLERANCE],
        'acquired_loss': [f for f, x in row['acquired_loss_change'].items() if x > TOLERANCE],
        'fresh_retention': [f for f, x in row['fresh_change'].items() if x < -TOLERANCE],
        'c3': [i for i, cert in enumerate(row['certificates']) if not cert['certified']],
        'insufficient_gain': row['gain'] < FLOOR,
    }


def geometry(row):
    return np.asarray([*row['initial_prediction_drift'].values(), *row['acquired_loss_change'].values()])


def base_features(row):
    before = matrix(row['before'])
    delta = matrix(row['variants']['ordinary_es'])-before
    values = np.asarray(row['preview'])
    return np.concatenate(([1., row['generation']/GENERATIONS, np.tanh(mean(row['search'])),
                            values[row['ordinary_preview_index']]-values.mean()],
                           before.ravel(), delta.ravel()/max(1e-8, np.linalg.norm(delta))))


def evaluate_panel(panels, references, row, probes_seed):
    variants = [matrix(row['variants'][slot]) for slot in SLOTS]
    cached = row['evaluations']
    fresh = [fresh_rows(cached[slot]) for slot in SLOTS]
    evaluated = [references.inspect(panels.score(w, 'protected'), r, fresh[-1]) for w, r in zip(variants, fresh)]
    for original, recomputed in zip(cached.values(), evaluated):
        assert abs(original['gain']-recomputed['gain']) < 1e-12
        assert original['violations']['fresh_retention'] == recomputed['violations']['fresh_retention']
    selected = choose('constructive_witness', variants, evaluated)
    closest = np.asarray([np.linalg.norm(variants[1]-w) for w in variants])
    blockers = {SLOTS[i]: flags(value) for i, value in enumerate(evaluated)
                if selected == len(SLOTS)-1 or (closest[i], i) < (closest[selected], selected)}
    perturbations, _, _ = probes(policy(variants[-1]), np.random.default_rng(probes_seed))
    probe_checks = [references.inspect(panels.score(p.weights, 'protected'), fresh[-1], fresh[-1])
                    for p in perturbations]
    slopes = np.stack([(geometry(a)-geometry(b))/(2*PROBE_RADIUS)
                       for a, b in zip(probe_checks[::2], probe_checks[1::2])])
    effect = variants[1]-variants[selected]
    return {'selected': SLOTS[selected], 'abstained': selected == len(SLOTS)-1,
            'feasible': [name for name, value in zip(SLOTS, evaluated) if value['eligible']],
            'correction': effect.tolist(), 'candidate_checks': dict(zip(SLOTS, evaluated)),
            'constraints_blocking_closer_candidates': blockers,
            'constraint_slack': (TOLERANCE-geometry(evaluated[-1])).tolist(),
            'directional_sensitivities': slopes.tolist()}


def report_gains(panels, row, name='report'):
    scores = {slot: panels.score(matrix(weights), name) for slot, weights in row['variants'].items()}
    by_family = {slot: {family: mean(r['efficiency'] for r in episodes if r['family'] == family)
                        for family in FAMILIES} for slot, episodes in scores.items()}
    baseline = by_family['incumbent']
    differences = {slot: {family: values[family]-baseline[family] for family in FAMILIES}
                   for slot, values in by_family.items()}
    return {slot: {'gain': mean(values.values()), 'family_change': values,
                   'passes': mean(values.values()) >= FLOOR and min(values.values()) >= -TOLERANCE}
            for slot, values in differences.items()}


def cross_panel(row):
    panels = row['panels']
    names = [p['selected'] for p in panels]
    evaluated = [[target['candidate_checks'][name] for target in panels] for name in names]
    feasible = [set(p['feasible']) for p in panels]
    available = set.union(*feasible)
    common = set.intersection(*feasible)
    counts = {slot: sum(slot in f for f in feasible) for slot in SLOTS}
    variants = row['variants']
    dist = {slot: float(np.linalg.norm(matrix(variants[slot])-matrix(variants['proposed']))) for slot in SLOTS}
    upper = max(available, key=lambda slot: (counts[slot], -dist[slot], -SLOTS.index(slot))) if available else None
    return {
        'selected_slots': names,
        'held_gate_positive_matrix': [[item['eligible'] for item in line] for line in evaluated],
        'protected_feasible_matrix': [[not (item['violations']['initial_predictions']
                                            or item['violations']['acquired_loss'] or item['violations']['c3'])
                                       for item in line] for line in evaluated],
        'held_gate_gain_matrix': [[item['gain'] for item in line] for line in evaluated],
        'harmful_matrix': [[item['harmful'] for item in line] for line in evaluated],
        'independent_fresh_positive': [row['independent_fresh'][slot]['passes'] for slot in names],
        'cross_panel_feasible_counts': counts, 'common_positive_slots': [s for s in SLOTS if s in common],
        'common_with_independent_fresh_gain': [s for s in SLOTS if s in common and row['independent_fresh'][s]['passes']],
        'best_retrospective_slot': upper, 'best_retrospective_count': counts[upper] if upper else 0,
        'union_positive_slots': [s for s in SLOTS if s in available],
    }


def make_record(seed, arm, row, panels, references, probe_seed, independent, cohort, donor=None):
    entry = {'seed': seed, 'arm': arm, 'generation': row['generation'], 'cohort': cohort, 'donor': donor,
             'archived_selected': row['selected'], 'before': row['before'], 'variants': row['variants'],
             'original_gate': row['evaluations'], 'search': row['search'], 'preview': row['preview'],
             'ordinary_preview_index': row['ordinary_preview_index'], 'current_input': base_features(row).tolist(),
             'panels': [evaluate_panel(panel, ref, row, probe_seed) for panel, ref in zip(panels, references)],
             'independent_fresh': independent}
    entry['cross_panel'] = cross_panel(entry)
    return entry


def recheck_archived(panels, refs, row, seed):
    # These original fixtures reconstruct both archived scores and the original winner.
    seed_stream = np.random.SeedSequence([271138, seed, row['generation']])
    replay = evaluate_panel(panels, refs, row, seed_stream)
    for slot, observed in replay['candidate_checks'].items():
        expected = row['evaluations'][slot]
        assert observed['eligible'] == expected['eligible']
        assert observed['violations'] == expected['violations']
        assert np.allclose(list(observed['protected_losses'].values()), list(expected['protected_losses'].values()),
                           rtol=0, atol=1e-12)
    assert replay['selected'] == row['selected']
    refs.commit(replay['candidate_checks'][row['selected']], row['generation'])


def replay(evaluator, reference, source, seen, out, start):
    entries = []
    for seed in DEV_SEEDS:
        guard(start)
        new_roles = [Panels(evaluator, reference, seed, 100+i, seen) for i in range(PANEL_COUNT)]
        transfer_roles = [Panels(evaluator, reference, seed, 200+i, seen) for i in range(PANEL_COUNT)]
        original = Panels(evaluator, reference, seed, 1, set())
        old_transfer = Panels(evaluator, reference, seed, 2, set())
        original_roster = read(source/f'report_{seed}.json')['task_rosters']
        transfer = read(source/f'transplant_{seed}.json')
        group = []
        for arm in ARMS:
            run = read(source/f'dev_{seed}_{arm}.json')
            baseline = matrix(run['initial'])
            references = [References(panel.score(baseline, 'protected')) for panel in new_roles]
            original_ref = References(original.score(baseline, 'protected'))
            for row in run['generations']:
                guard(start)
                probe_seed = np.random.SeedSequence([271138, seed, row['generation']])
                entry = make_record(seed, arm, row, new_roles, references, probe_seed, report_gains(original, row), 'development')
                group.append(entry)
                recheck_archived(original, original_ref, row, seed)
                # The archived chronology of committed policy states is fixed across
                # panels. Each panel measures its own loss at those same checkpoints.
                for ref, panel in zip(references, entry['panels']):
                    ref.commit(panel['candidate_checks'][row['selected']], row['generation'])
        for arm, condition in transfer['conditions'].items():
            row = condition['development']
            baseline = matrix(row['before'])
            references = [References(panel.score(baseline, 'protected')) for panel in transfer_roles]
            probe_seed = np.random.SeedSequence([402749, seed])
            group.append(make_record(seed, arm, row, transfer_roles, references, probe_seed,
                                     report_gains(old_transfer, row), 'transplant', transfer['donor_seed']))
        assert all(original_roster[k] == [list(x) for x in v] for k, v in original.rosters().items())
        assert all(transfer['task_rosters'][k] == [list(x) for x in v] for k, v in old_transfer.rosters().items())
        roster = {cohort: [panel.rosters()['protected_0'] for panel in panels]
                  for cohort, panels in (('development', new_roles), ('transplant', transfer_roles))}
        entries.extend(group)
        write(out/f'panels_{seed}.json', {'seed': seed, 'protected_task_rosters': roster, 'states': group})
        print(f'S2-B replayed {len(group)} frozen states for seed {seed}', flush=True)
    assert len(entries) == 176
    return entries


def variability(entries):
    pairs = np.asarray(list(combinations(range(PANEL_COUNT), 2)))
    states = np.asarray([[np.ravel(p['correction']) for p in row['panels']] for row in entries])
    abstention = np.asarray([[p['abstained'] for p in row['panels']] for row in entries])
    a, b = (states[:, pairs[:, i]] for i in (0, 1))
    squared = .5*np.sum((a-b)**2, axis=-1)
    left, right = (abstention[:, pairs[:, i]] for i in (0, 1))
    mixed = left != right
    committed = ~left & ~right
    length_a, length_b = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    length = .5*(length_a-length_b)**2
    direction = np.maximum(0., squared-length)
    assert np.allclose(squared[left & right], 0.)
    within = squared.mean(axis=-1)
    mean_trace = np.var(states.mean(axis=1), axis=0, ddof=1).sum()
    between = mean_trace-within.mean()/PANEL_COUNT
    pieces = {'abstain_vs_commit': float((squared*mixed).mean()), 'commit_magnitude': float((length*committed).mean()),
              'commit_direction': float((direction*committed).mean())}
    assert abs(sum(pieces.values())-within.mean()) < 1e-12
    seed_means = {seed: mean(v for v, row in zip(within, entries) if row['seed'] == seed) for seed in DEV_SEEDS}
    return {'states': len(entries), 'within': float(within.mean()), 'between': float(between),
            'total': float(within.mean()+between), 'fraction_unexplained': float(within.mean()/(within.mean()+between)),
            'components': pieces, 'abstention_rate': float(abstention.mean()),
            'states_with_mixed_abstention': int((abstention.any(axis=1) & ~abstention.all(axis=1)).sum()),
            'by_seed_within': seed_summary(seed_means)}


def generalization(entries):
    def stats(group):
        abstain = selected = total = positive = positive_independent = feasible = harmful = 0
        common = union = oracle = common_independent = 0
        for item in group:
            cross = item['cross_panel']
            common += bool(cross['common_positive_slots'])
            common_independent += bool(cross['common_with_independent_fresh_gain'])
            union += bool(cross['union_positive_slots'])
            oracle += cross['best_retrospective_count']
            for i, slot in enumerate(cross['selected_slots']):
                abstain += slot == 'incumbent'
                if slot == 'incumbent':
                    continue
                selected += 1
                for j in range(PANEL_COUNT):
                    if i == j:
                        continue
                    total += 1
                    feasible += cross['protected_feasible_matrix'][i][j]
                    passed = cross['held_gate_positive_matrix'][i][j]
                    positive += passed
                    positive_independent += passed and cross['independent_fresh_positive'][i]
                    harmful += cross['harmful_matrix'][i][j]
        return {'states': len(group), 'common': common, 'common_independent_fresh': common_independent,
                'at_least_one_panel': union, 'source_abstentions': abstain, 'source_positive_commits': selected,
                'destination_evaluations': total, 'destination_protected_feasible': feasible,
                'destination_feasible_with_fixed_positive_gain': positive,
                'destination_feasible_with_independent_positive_gain': positive_independent,
                'destination_harmful': harmful, 'oracle_positive_destinations': oracle,
                'oracle_panel_opportunities': PANEL_COUNT*len(group)}
    return {**{cohort: stats([x for x in entries if x['cohort'] == cohort]) for cohort in ('development', 'transplant')},
            **{arm: stats([x for x in entries if x['arm'] == arm]) for arm in ARMS},
            'development_by_seed': {str(seed): stats([x for x in entries if x['seed'] == seed
                                                     and x['cohort'] == 'development']) for seed in DEV_SEEDS}}
