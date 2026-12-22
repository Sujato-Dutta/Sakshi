"""S2-B frozen protected-panel and repair generalization audit."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
from scipy.special import logit

from sakshi.recursive.s1_tasks import EpisodeEvaluator
from sakshi_s1 import LAB, OPERATOR_KEY, ROOT, SUPPLIED, fingerprint, write
from s1b_archive import read, seed_summary
from s2_plasticity import DEV_SEEDS, SLOTS, matrix
from s2b_panel_audit import ARMS, CPU_LIMIT, PANEL_COUNT, boot, generalization, replay, variability


RIDGE = 1.


def matched_protection(source):
    """Compare chronological prefixes of the actual frozen trajectories."""
    names = ('binary_witness', 'constructive_witness')
    result = {}
    for seed in DEV_SEEDS:
        report = read(source/f'report_{seed}.json')['arms']
        trajectories = {}
        for arm in names:
            dev = read(source/f'dev_{seed}_{arm}.json')['generations']
            start = report[arm][0]['incumbent_efficiency']
            cumulative = {'committed': 0, 'harmful': 0, 'nonharmful_positive': 0, 'final_efficiency': start,
                          'max_initial_loss_rise': 0., 'max_initial_prediction_drift': 0.,
                          'max_acquired_loss_rise': 0., 'opportunities_consumed': 0}
            prefixes = [cumulative.copy()]
            for row, blind in zip(dev, report[arm]):
                slot = row['selected']
                outcome = blind['results'][slot]
                commit = slot != 'incumbent' and row['deployed_norm'] > 1e-12
                cumulative['opportunities_consumed'] += 1
                cumulative['final_efficiency'] = outcome['efficiency']
                cumulative['max_initial_loss_rise'] = max(cumulative['max_initial_loss_rise'],
                                                          *outcome['initial_loss_change'].values())
                cumulative['max_initial_prediction_drift'] = max(cumulative['max_initial_prediction_drift'],
                                                                 *outcome['initial_prediction_drift'].values())
                cumulative['max_acquired_loss_rise'] = max(cumulative['max_acquired_loss_rise'],
                                                           *outcome['acquired_loss_change'].values())
                if commit:
                    cumulative['committed'] += 1
                    cumulative['harmful'] += outcome['harmful']
                    cumulative['nonharmful_positive'] += outcome['gain'] >= .001 and not outcome['harmful']
                prefixes.append(cumulative.copy())
            trajectories[arm] = prefixes
        count = min(p[-1]['committed'] for p in trajectories.values())
        budget = min(p[-1]['harmful'] for p in trajectories.values())
        same_k = {arm: next(r for r in p if r['committed'] == count) for arm, p in trajectories.items()}
        same_risk = {arm: max((r for r in p if r['harmful'] <= budget), key=lambda r: r['opportunities_consumed'])
                     for arm, p in trajectories.items()}
        result[str(seed)] = {'prefixes': trajectories, 'commitment_count': count, 'harmful_budget': budget,
                             'matched_count': same_k, 'matched_risk': same_risk,
                             'full': {name: p[-1] for name, p in trajectories.items()}}
    aggregate = {}
    for mode in ('full', 'matched_count', 'matched_risk'):
        arms = {}
        for arm in names:
            group = [row[mode][arm] for row in result.values()]
            committed = sum(r['committed'] for r in group)
            harmful = sum(r['harmful'] for r in group)
            arms[arm] = {'commitments': committed, 'harmful': harmful, 'opportunities': len(group)*6,
                         'opportunities_consumed': sum(r['opportunities_consumed'] for r in group),
                         'harmful_per_opportunity': harmful/(len(group)*6),
                         'harmful_per_commitment': harmful/committed if committed else None,
                         'nonharmful_positive': sum(r['nonharmful_positive'] for r in group),
                         'final_efficiency': mean(r['final_efficiency'] for r in group)}
            arms[arm].update({k: max(r[k] for r in group) for k in ('max_initial_loss_rise',
                                                                   'max_initial_prediction_drift',
                                                                   'max_acquired_loss_rise')})
        effect = seed_summary({k: row[mode][names[1]]['final_efficiency']-row[mode][names[0]]['final_efficiency']
                               for k, row in result.items()})
        aggregate[mode] = {'arms': arms, 'paired_final_effect': effect}
    paired = np.array(list(aggregate['full']['paired_final_effect']['by_seed'].values()))
    observed = abs(paired.mean())
    permuted = np.array(list(product((-1, 1), repeat=len(paired)))) @ paired / len(paired)
    return {'per_seed': result, 'comparisons': aggregate, 'full_efficiency_exact_sign_flip_p': float(
        (np.abs(permuted) >= observed-1e-12).mean())}


def fit_ridge(train_x, train_y, test_x):
    """Center in the training fold and apply one fixed regularization strength."""
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-9] = 1.
    x = (train_x-center)/scale
    y = train_y-train_y.mean(axis=0)
    coefficients = np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]), x.T@y)
    return train_y.mean(axis=0)+((test_x-center)/scale)@coefficients


def information(entries):
    features = {name: [] for name in ('current', 'with_slack', 'with_sensitivities', 'with_both')}
    samples, targets, slates = [], [], []
    for row in entries:
        current = row['current_input']
        proposed = matrix(row['variants']['proposed'])
        vectors = np.stack([(proposed-matrix(row['variants'][slot])).ravel() for slot in SLOTS])
        for panel, record in enumerate(row['panels']):
            slack = record['constraint_slack']
            slopes = np.ravel(record['directional_sensitivities']).tolist()
            for name, x in zip(features, (current, current+slack, current+slopes, current+slack+slopes)):
                features[name].append(x)
            samples.append((row['seed'], row['donor'], row['cohort'], row['arm'], row['generation'], panel, record))
            targets.append(np.ravel(record['correction']))
            slates.append(vectors)
    targets = np.asarray(targets)
    slates = np.asarray(slates)
    features = {k: np.asarray(v) for k, v in features.items()}
    seed_ids = np.asarray([s[0] for s in samples])
    donors = np.asarray([s[1] or 0 for s in samples])
    development = np.asarray([s[2] == 'development' for s in samples])
    prediction_rows, comparisons = [], {}
    for cohort in ('development', 'transplant'):
        totals = {name: {} for name in ('zero', 'train_mean', *features)}
        for seed in DEV_SEEDS:
            test = (seed_ids == seed) & (development == (cohort == 'development'))
            train = (seed_ids != seed) & development
            if cohort == 'transplant':
                (donor,) = np.unique(donors[test])
                train &= seed_ids != donor
            test_ids = np.flatnonzero(test)
            prediction = {'zero': np.zeros_like(targets[test]),
                          'train_mean': np.broadcast_to(targets[train].mean(axis=0), targets[test].shape)}
            prediction.update({name: fit_ridge(x[train], targets[train], x[test]) for name, x in features.items()})
            fold = {i: {} for i in test_ids}
            for name, values in prediction.items():
                mse = np.sum((values-targets[test])**2, axis=1)
                nearest = np.linalg.norm(values[:, None, :]-slates[test], axis=2).argmin(axis=1)
                useful = correct = abstention_correct = 0
                for offset, (i, j) in enumerate(zip(test_ids, nearest)):
                    slot = SLOTS[j]
                    card = samples[i][-1]
                    use = slot in card['feasible']
                    # Identical slot vectors are behaviorally equivalent.
                    truth = np.array_equal(slates[i, j], targets[i])
                    abstention = (slot == 'incumbent') == card['abstained']
                    useful += use
                    correct += truth
                    abstention_correct += abstention
                    fold[i][name] = {'squared_error': float(mse[offset]), 'nearest_slot': slot,
                                     'feasible_positive': use, 'exact_vector': truth,
                                     'abstention_correct': abstention, 'prediction': values[offset].tolist()}
                n = len(test_ids)
                totals[name][seed] = {'mse': float(mse.mean()), 'feasible_positive_rate': useful/n,
                                      'exact_vector_rate': correct/n, 'abstention_accuracy': abstention_correct/n}
            for i in test_ids:
                s, donor, _, arm, g, panel, _ = samples[i]
                prediction_rows.append({'seed': s, 'donor': donor, 'cohort': cohort, 'arm': arm, 'generation': g,
                                        'panel': panel, 'results': fold[i]})
        effects = {name: seed_summary({seed: totals['current'][seed]['mse']-group[seed]['mse'] for seed in DEV_SEEDS})
                   for name, group in totals.items() if name.startswith('with_')}
        comparisons[cohort] = {'models': {name: {key: seed_summary({s: v[key] for s, v in group.items()})
                                                for key in next(iter(group.values()))}
                                          for name, group in totals.items()}, 'paired_mse_reduction_vs_current': effects}
    return {'ridge': RIDGE, 'comparisons': comparisons, 'predictions': prediction_rows}


def main():
    start = time.process_time()
    wall = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s2b')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use a new empty output directory')
    source = ROOT/'results/s2'
    evidence = boot(source)
    manifest = read(source/'manifest.json')
    current_sources = [Path(__file__).with_name(name) for name in manifest['source_sha256']
                       if name != 's2_witness_measurement.py']
    assert all(fingerprint(path) == manifest['source_sha256'][path.name] for path in current_sources)
    integration = read(source/'supplied_historical_replay.json')['integration_source_sha256']
    assert all(fingerprint(Path(__file__).with_name(name)) == digest for name, digest in integration.items())
    write(args.output/'manifest.json', {'device': 'cpu', 'seeds': DEV_SEEDS, 'panels': PANEL_COUNT,
                                        'cpu_limit_seconds': CPU_LIMIT, 'ridge': RIDGE, 'archive': evidence,
                                        'source_sha256': {p.name: fingerprint(p) for p in
                                                          (Path(__file__), Path(__file__).with_name('s2b_panel_audit.py'))},
                                        'confirmation_bank_accessed': False})
    write(args.output/'matched_protection.json', matched_protection(source))
    sys.path.insert(0, str(LAB))
    from experiment import back, forward, sample

    with np.load(SUPPLIED, allow_pickle=False) as saved:
        reference = saved[OPERATOR_KEY]
    reference.setflags(write=False)
    evaluator = EpisodeEvaluator(sample, forward, back, logit(reference))
    seen = set()
    for seed in DEV_SEEDS:
        for name in ('report', 'transplant'):
            for ids in read(source/f'{name}_{seed}.json')['task_rosters'].values():
                seen.update(map(tuple, ids))
    baseline_seen = len(seen)
    entries = replay(evaluator, reference, source, seen, args.output, start)
    groups = {arm: [r for r in entries if r['arm'] == arm] for arm in ARMS}
    groups.update({cohort: [r for r in entries if r['cohort'] == cohort] for cohort in ('development', 'transplant')})
    write(args.output/'correction_variance.json', {name: variability(rows) for name, rows in groups.items()})
    write(args.output/'repair_generalization.json', generalization(entries))
    write(args.output/'information_audit.json', information(entries))
    assert boot(source) == evidence
    write(args.output/'run.json', {'complete': True, 'archive_verified': True, 'states': len(entries),
                                  'new_protected_tasks': len(seen)-baseline_seen, 'ledger': dict(evaluator.ledger),
                                  'cpu_seconds': time.process_time()-start, 'wall_seconds': time.perf_counter()-wall})


if __name__ == '__main__':
    main()
