"""Verify replay artifacts and compare methods on common frozen states."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from sakshi_s1 import LAB, ROOT, SUPPLIED, fingerprint, write
from sakshi_s1b import historical_tasks
from s1b_archive import load_archive, read
from s2_plasticity import DEV_SEEDS, FLOOR, SLOTS, TOLERANCE, matrix
from s2b_panel_audit import PANEL_COUNT, boot


def common_state_comparison(entries):
    rows = []
    for seed in DEV_SEEDS:
        group = [r for r in entries if r['seed'] == seed and r['arm'] == 'constructive_witness']
        for source in range(PANEL_COUNT):
            binary = [(r, 'ordinary_es') for r in group if 'ordinary_es' in r['panels'][source]['feasible']]
            constructive = [(r, r['panels'][source]['selected']) for r in group
                            if not r['panels'][source]['abstained']]
            for row, slot in binary:
                assert np.array_equal(matrix(row['variants'][slot]),
                                      matrix(row['variants'][row['panels'][source]['selected']]))
            ranked = sorted(constructive, key=lambda pair: (-pair[0]['original_gate'][pair[1]]['gain'],
                                                           pair[0]['generation']))
            for method, choices in (('binary', binary), ('constructive', constructive),
                                    ('constructive_count_matched', ranked[:len(binary)])):
                selected = {r['generation']: slot for r, slot in choices}
                for destination in range(PANEL_COUNT):
                    if destination == source:
                        continue
                    stats = Counter()
                    gain = 0.
                    for row in group:
                        stats['opportunities'] += 1
                        slot = selected.get(row['generation'])
                        if slot is None:
                            continue
                        stats['committed'] += 1
                        judged = row['panels'][destination]['candidate_checks'][slot]
                        stats['harmful'] += judged['harmful']
                        stats['nonharmful_positive'] += judged['eligible'] and row['independent_fresh'][slot]['passes']
                        gain += row['independent_fresh'][slot]['gain']
                    rows.append({'seed': seed, 'source_panel': source, 'destination_panel': destination, 'method': method,
                                 'counts': dict(stats), 'independent_gain_sum': gain})
    result = {}
    for method in ('binary', 'constructive', 'constructive_count_matched'):
        counts = Counter()
        selected = [row for row in rows if row['method'] == method]
        for row in selected:
            counts.update(row['counts'])
        result[method] = {**counts, 'harmful_per_opportunity': counts['harmful']/counts['opportunities'],
                          'harmful_per_commitment': counts['harmful']/counts['committed'],
                          'mean_independent_gain_per_opportunity': sum(r['independent_gain_sum'] for r in selected)
                          /counts['opportunities']}
    assert result['binary']['committed'] == result['constructive_count_matched']['committed']
    return {'pooled': result, 'paired_rows': rows, 'scope': 'same archived incumbent and slate on each opportunity'}


def shared_panel_variance(group):
    """Cross-column covariance removes shared-panel effects in the between-state estimate."""
    x = np.asarray([[np.ravel(p['correction']) for p in row['panels']] for row in group])
    centered = x-x.mean(axis=0)
    pairs = [(i, j) for i in range(PANEL_COUNT) for j in range(i+1, PANEL_COUNT)]
    between = mean((centered[:, i]*centered[:, j]).sum()/(len(group)-1) for i, j in pairs)
    within = np.var(x, axis=1, ddof=1).sum(axis=-1).mean()
    return {'between': between, 'within': float(within), 'within_fraction': float(within/(within+between))}


def transfer_failures(entries):
    counts = Counter()
    total = 0
    for row in entries:
        for i, selected in enumerate(row['cross_panel']['selected_slots']):
            if selected == 'incumbent':
                continue
            for j, target in enumerate(row['panels']):
                if i == j:
                    continue
                total += 1
                card = target['candidate_checks'][selected]
                for mode, violated in card['violations'].items():
                    counts[mode] += violated
                for family in card['initial_prediction_drift']:
                    counts[f'initial_predictions/{family}'] += card['initial_prediction_drift'][family] > TOLERANCE
                    counts[f'acquired_loss/{family}'] += card['acquired_loss_change'][family] > TOLERANCE
    return {'transfer_evaluations': total, 'violations': dict(counts)}


def inspect(entries):
    checks = 0
    for row in entries:
        proposed = matrix(row['variants']['proposed'])
        for i, panel in enumerate(row['panels']):
            available = []
            for name, card in panel['candidate_checks'].items():
                assert abs(card['gain']-row['original_gate'][name]['gain']) < 1e-12
                assert card['eligible'] == (card['gain'] >= FLOOR and not any(card['violations'].values()))
                if card['eligible']:
                    available.append((np.linalg.norm(proposed-matrix(row['variants'][name])), SLOTS.index(name), name))
                checks += 1
            selected = min(available)[-1] if available else 'incumbent'
            assert selected == panel['selected']
            assert np.array_equal(np.array(panel['correction']), proposed-matrix(row['variants'][selected]))
            assert row['cross_panel']['held_gate_positive_matrix'][i][i] == (selected != 'incumbent')
            for j, destination in enumerate(row['panels']):
                card = destination['candidate_checks'][selected]
                assert row['cross_panel']['held_gate_positive_matrix'][i][j] == card['eligible']
                assert row['cross_panel']['harmful_matrix'][i][j] == card['harmful']
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s2b')
    args = parser.parse_args()
    out = args.output
    entries, ids = [], set()
    s1_manifest = read(ROOT/'results/s1/pilot/manifest.json')
    frozen_sources = [Path(__file__).with_name('sakshi_s1.py'), LAB/'experiment.py',
                      *(ROOT/'src/sakshi/recursive').glob('*.py')]
    assert all(fingerprint(path) == s1_manifest['source_sha256'][path.name] for path in frozen_sources)
    assert fingerprint(SUPPLIED) == s1_manifest['reference_archive_sha256']
    prior, _ = load_archive(ROOT/'results/s1')
    prior_ids = historical_tasks(prior)
    for file in (ROOT/'results/s1b').glob('transplant_g*.json'):
        for roster in read(file)['accounting']['task_rosters'].values():
            prior_ids.update(map(tuple, roster))
    for seed in DEV_SEEDS:
        panel_file = read(out/f'panels_{seed}.json')
        entries.extend(panel_file['states'])
        for cohort in panel_file['protected_task_rosters'].values():
            for roster in cohort:
                assert len(roster) == 6 and len(set(map(tuple, roster))) == 6
                assert not ids.intersection(map(tuple, roster))
                ids.update(map(tuple, roster))
    run = read(out/'run.json')
    assert run['complete'] and run['archive_verified'] and run['cpu_seconds'] < 900
    assert len(entries) == run['states'] == 176
    assert len(ids) == run['new_protected_tasks'] == 768
    assert not ids.intersection(prior_ids)
    for row in entries:
        seed, arm, generation = (row[k] for k in ('seed', 'arm', 'generation'))
        source = ROOT/'results/s2'
        if row['cohort'] == 'development':
            saved = read(source/f'dev_{seed}_{arm}.json')['generations'][generation-1]
        else:
            saved = read(source/f'transplant_{seed}.json')['conditions'][arm]['development']
        assert all(row[k] == saved[k] for k in ('before', 'variants', 'search', 'preview', 'ordinary_preview_index'))
        assert row['original_gate'] == saved['evaluations']
    checks = inspect(entries)
    assert checks == 11264
    info = read(out/'information_audit.json')
    assert len(info['predictions']) == 1408
    assert all((row['cohort'] == 'development' and row['donor'] is None) or row['seed'] != row['donor']
               for row in info['predictions'])
    for category, analysis in info['comparisons'].items():
        records = [row for row in info['predictions'] if row['cohort'] == category]
        for name, model in analysis['models'].items():
            for seed in DEV_SEEDS:
                loss = mean(r['results'][name]['squared_error'] for r in records if r['seed'] == seed)
                assert abs(loss-model['mse']['by_seed'][str(seed)]) < 1e-12
    assert boot(ROOT/'results/s2') == read(out/'manifest.json')['archive']
    write(out/'matched_common_states.json', common_state_comparison(entries))
    write(out/'validation.json', {'archived_selections_reproduced': 144, 'states': len(entries),
                                   'protected_task_ids': len(ids), 'candidate_checks_recomputed': checks,
                                   'held_out_prediction_records_checked': len(info['predictions']),
                                   's1_and_s1b_task_ids_disjoint': True,
                                   's1_task_generator_and_operator_archive_verified': True,
                                   'shared_panel_variance_sensitivity': {
                                       name: shared_panel_variance([r for r in entries if r['cohort'] == name])
                                       for name in ('development', 'transplant')},
                                   'transfer_failures': {name: transfer_failures([r for r in entries if r['cohort'] == name])
                                                         for name in ('development', 'transplant')},
                                   's2_archive_integrity_verified': True})
    print(f'Verified {checks} feasibility decisions and {len(info["predictions"])} prediction records.')


if __name__ == '__main__':
    main()
