"""S2 CPU development pilot with immutable reference behavior and bounded repair."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
from scipy.special import logit

from sakshi.recursive.s1_policy import initial
from sakshi.recursive.s1_tasks import EpisodeEvaluator
from sakshi_s1 import LAB, OPERATOR_KEY, ROOT, SUPPLIED, fingerprint, write
from sakshi_s1b import historical_tasks
from s1b_archive import load_archive, read, seed_summary
from s2_plasticity import (ARMS, BANK_SIZE, DEV_SEEDS, FLOOR, GENERATIONS, SLOTS, TOLERANCE,
                           CorrectionModel, Panels, References, assess_frozen, round_step)
from s2_witness_measurement import historical_replay, synthetic


CPU_LIMIT = 1770


def guard(start):
    if time.process_time()-start > CPU_LIMIT:
        raise RuntimeError('S2 reached its CPU budget')


def freezes(panels, seed, start, output):
    runs, planned = {}, []
    for arm in ARMS:
        baseline = initial('ordinary_meta_learning', seed).weights
        state = baseline
        start_counts = Counter(panels.logical)
        references = References(panels.score(baseline, 'protected'))
        model = CorrectionModel() if arm in ('learned_corrections', 'shuffled_corrections') else None
        model_history = {}
        rows = []
        for generation in range(1, GENERATIONS+1):
            guard(start)
            rng = np.random.default_rng(np.random.SeedSequence([271138, seed, generation]))
            shuffled = np.random.SeedSequence([430842, seed, generation]) if arm == 'shuffled_corrections' else None
            row, state = round_step(panels, references, state, generation, arm, rng, model, shuffled)
            rows.append(row)
            if model is not None:
                model_history[str(generation)] = list(model.records)
        planned.append(panels.logical-start_counts)
        runs[arm] = {'seed': seed, 'arm': arm, 'initial': baseline.tolist(), 'generations': rows,
                     'model_history': model_history, 'logical_episodes': dict(planned[-1])}
        write(output/f'dev_{seed}_{arm}.json', runs[arm])
    assert all(ledger == planned[0] for ledger in planned)
    return runs


def observe_reports(panels_by_seed, runs, output):
    observations = {}
    for seed, panels in panels_by_seed.items():
        checked, planned = {}, []
        for arm, item in runs[seed].items():
            before = Counter(panels.logical)
            checked[arm] = assess_frozen(panels, np.asarray(item['initial']), item['generations'])
            planned.append(panels.logical-before)
        assert all(x == planned[0] for x in planned)
        observations[seed] = checked
        write(output/f'report_{seed}.json', {'arms': checked, 'task_rosters': panels.rosters(),
                                             'logical_episodes_per_arm': dict(planned[0])})
    return observations


def diagnostic_row(row, blind):
    evaluated = blind['results']
    ordinary, proposed, deployed = (evaluated[k] for k in ('ordinary_es', 'proposed', row['selected']))
    committed = row['selected'] != 'incumbent' and row['deployed_norm'] > 1e-12
    return {'efficiency': deployed['efficiency'], 'blind_gain': deployed['gain'], 'committed': committed,
            'positive_blind_commit': committed and deployed['gain'] >= FLOOR,
            'ordinary_harmful': ordinary['harmful'], 'proposed_harmful': proposed['harmful'],
            'deployed_harmful': deployed['harmful'], 'harmful_commit': committed and deployed['harmful'],
            'useful_repair_of_harm': proposed['harmful'] and committed and not deployed['harmful']
            and deployed['gain'] >= FLOOR,
            'dev_proposed_harmful': row['evaluations']['proposed']['harmful'],
            'dev_deployed_harmful': row['evaluations'][row['selected']]['harmful'],
            'dev_useful_repair_of_harm': row['evaluations']['proposed']['harmful'] and committed
            and row['evaluations'][row['selected']]['eligible'],
            'blind_c3_violation': deployed['violations']['c3'],
            'blind_acquired_violation': deployed['violations']['acquired_loss'],
            'blind_initial_prediction_violation': deployed['violations']['initial_predictions'],
            'max_acquired_change': max(deployed['acquired_loss_change'].values()),
            'max_initial_prediction_drift': max(deployed['initial_prediction_drift'].values()),
            'initial_loss_change': deployed['initial_loss_change'],
            'residual_norm': row['residual_norm'], 'residual_fraction': row['residual_fraction'],
            'deployed_norm': row['deployed_norm'], 'proposal_norm': row['proposal_norm'],
            'total_correction_norm': row['total_correction_norm']}


def paired(values_a, values_b):
    return seed_summary({seed: x-values_b[seed] for seed, x in values_a.items()})


def development_summary(runs, reports):
    stats, seed_values, rows = {}, {}, {}
    for arm in ARMS:
        by_seed = {}
        for seed in DEV_SEEDS:
            report = reports[seed][arm]
            current = [diagnostic_row(r, b) for r, b in zip(runs[seed][arm]['generations'], report)]
            before = report[0]['incumbent_efficiency']
            by_seed[seed] = {'start': before, 'final': current[-1]['efficiency'], 'generations': current}
        rows[arm] = by_seed
        seed_values[arm] = {seed: r['final'] for seed, r in by_seed.items()}
        stats[arm] = {'initial': seed_summary({seed: r['start'] for seed, r in by_seed.items()}),
                      'final': seed_summary(seed_values[arm]),
                      'gain': seed_summary({seed: r['final']-r['start'] for seed, r in by_seed.items()})}
        boolean = [k for k, v in by_seed[DEV_SEEDS[0]]['generations'][0].items() if isinstance(v, bool)]
        stats[arm]['counts'] = {k: sum(item[k] for seed in by_seed.values() for item in seed['generations'])
                                for k in boolean}
        stats[arm]['generations'] = []
        for generation in range(GENERATIONS):
            group = {seed: r['generations'][generation] for seed, r in by_seed.items()}
            stats[arm]['generations'].append({
                k: seed_summary({seed: item[k] for seed, item in group.items()}) for k in
                ('efficiency', 'blind_gain', 'residual_norm', 'residual_fraction', 'total_correction_norm',
                 'proposal_norm', 'deployed_norm')})
    pairs = (('binary_witness', 'ordinary_es'), ('constructive_witness', 'binary_witness'),
             ('constructive_witness', 'ordinary_es'), ('learned_corrections', 'constructive_witness'),
             ('learned_corrections', 'shuffled_corrections'), ('learned_corrections', 'freeze_all'))
    return {'arms': stats, 'paired_final': {f'{a}_vs_{b}': paired(seed_values[a], seed_values[b]) for a, b in pairs},
            'per_seed': rows}


def transplants(evaluator, reference, runs, seen, start, output):
    trials, physical_before = {}, Counter(evaluator.ledger)
    conditions = ('constructive_reference', 'learned_generation_3', 'learned_generation_6',
                  'shuffled_generation_6')
    for j, seed in enumerate(DEV_SEEDS):
        guard(start)
        donor = DEV_SEEDS[(j+1) % len(DEV_SEEDS)]
        panels = Panels(evaluator, reference, seed, 2, seen)
        base = initial('ordinary_meta_learning', seed+10000).weights
        records = runs[donor]['learned_corrections']['model_history']
        shuffled = runs[donor]['shuffled_corrections']['model_history']
        traces, planned = {}, []
        for name, history in zip(conditions, (None, records['3'], records['6'], shuffled['6'])):
            begin = Counter(panels.logical)
            references = References(panels.score(base, 'protected'))
            rng = np.random.default_rng(np.random.SeedSequence([402749, seed]))
            shuffler = np.random.SeedSequence([202472, seed]) if name.startswith('shuffled') else None
            model = CorrectionModel(history) if history is not None else None
            row, _ = round_step(panels, references, base, 1, 'constructive_witness', rng, model, shuffler)
            traces[name] = {'donor_seed': donor, 'history_count': len(history) if history is not None else 0,
                            'development': row, 'report': assess_frozen(panels, base, [row])[0]}
            planned.append(panels.logical-begin)
        assert all(x == planned[0] for x in planned)
        ordinary = [c['development']['variants']['ordinary_es'] for c in traces.values()]
        assert all(x == ordinary[0] for x in ordinary)
        trials[seed] = traces
        write(output/f'transplant_{seed}.json', {'recipient_seed': seed, 'donor_seed': donor,
                                                'conditions': traces, 'task_rosters': panels.rosters(),
                                                'logical_episodes_per_condition': dict(planned[0])})
    outcomes = {name: {seed: diagnostic_row(trial[name]['development'], trial[name]['report'])
                       for seed, trial in trials.items()} for name in conditions}
    fields = ('blind_gain', 'residual_norm', 'residual_fraction', 'total_correction_norm', 'deployed_norm',
              'proposal_norm')
    compare = (('learned_generation_6', 'constructive_reference'), ('learned_generation_6', 'learned_generation_3'),
               ('learned_generation_6', 'shuffled_generation_6'))
    return {
        'conditions': {name: {'means': {k: seed_summary({s: r[k] for s, r in group.items()}) for k in fields},
                              'counts': {k: sum(row[k] for row in group.values()) for k in
                                         ('committed', 'positive_blind_commit', 'proposed_harmful',
                                          'harmful_commit', 'useful_repair_of_harm')}}
                       for name, group in outcomes.items()},
        'paired': {f'{a}_vs_{b}': {k: paired({s: r[k] for s, r in outcomes[a].items()},
                                            {s: r[k] for s, r in outcomes[b].items()}) for k in fields}
                   for a, b in compare},
        'physical_ledger': dict(Counter(evaluator.ledger)-physical_before), 'per_seed': outcomes}


def main():
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s2')
    parser.add_argument('--historical-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use a new empty output directory')
    s1, s1b = ROOT/'results/s1', ROOT/'results/s1b'
    snapshots, archive = load_archive(s1)
    frozen_s1b = s1b/'s1b_raw_results.zip'
    assert fingerprint(frozen_s1b) == 'ee5134d8e620fe85e18ee0647ccfe624674152fcc5827d7fc29f8a59fcb2d785'
    s1_manifest = read(s1/'pilot/manifest.json')
    original_sources = [Path(__file__).with_name('sakshi_s1.py'), LAB/'experiment.py',
                        *(ROOT/'src/sakshi/recursive').glob('*.py')]
    assert all(fingerprint(p) == s1_manifest['source_sha256'][p.name] for p in original_sources)
    assert fingerprint(SUPPLIED) == s1_manifest['reference_archive_sha256']
    manifest = {'device': 'cpu', 'cpu_limit_seconds': CPU_LIMIT, 'development_seeds': DEV_SEEDS,
                'generations': GENERATIONS, 'arms': ARMS, 'correction_slots': SLOTS, 'bank_size_per_family': BANK_SIZE,
                'tolerance': TOLERANCE, 'improvement_floor': FLOOR,
                'source_sha256': {p.name: fingerprint(p) for p in (Path(__file__), *Path(__file__).parent.glob('s2_*.py'))},
                's1_archive': archive, 's1b_bundle_sha256': fingerprint(frozen_s1b),
                'confirmation_bank_accessed': False, 'supplied_audit_script_available': False,
                'synthetic_reconstruction': 'Independent Gaussian logistic slope experiment'}
    write(args.output/'manifest.json', manifest)
    sys.path.insert(0, str(LAB))
    from experiment import back, forward, sample

    with np.load(SUPPLIED, allow_pickle=False) as weights:
        reference = weights[OPERATOR_KEY]
    reference.setflags(write=False)
    evaluator = EpisodeEvaluator(sample, forward, back, logit(reference))
    write(args.output/'historical_replay.json', historical_replay(evaluator, snapshots, TOLERANCE, FLOOR))
    write(args.output/'synthetic_measurement.json', synthetic(TOLERANCE))
    print('S2 historical replay and independent synthetic diagnostic complete', flush=True)
    if args.historical_only:
        return
    seen = historical_tasks(snapshots)
    for path in s1b.glob('transplant_g*.json'):
        for bank in read(path)['accounting']['task_rosters'].values():
            seen.update(map(tuple, bank))
    known = len(seen)
    start_dev = time.process_time()
    panels = {seed: Panels(evaluator, reference, seed, 1, seen) for seed in DEV_SEEDS}
    runs = {}
    for seed in DEV_SEEDS:
        runs[seed] = freezes(panels[seed], seed, start_cpu, args.output)
        print(f'S2 froze six conditions for seed {seed}', flush=True)
    reports = observe_reports(panels, runs, args.output)
    write(args.output/'development_summary.json', development_summary(runs, reports))
    dev_ledger = dict(evaluator.ledger)
    end_dev = time.process_time()
    print('S2 development and blind report complete', flush=True)
    write(args.output/'transplant_summary.json', transplants(evaluator, reference, runs, seen, start_cpu, args.output))
    _, post = load_archive(s1)
    assert post == archive and fingerprint(frozen_s1b) == manifest['s1b_bundle_sha256']
    write(args.output/'run.json', {'development_and_report_ledger': dev_ledger, 'total_ledger': dict(evaluator.ledger),
                                  'development_cpu_seconds': end_dev-start_dev, 'fresh_task_ids': len(seen)-known,
                                  'cpu_seconds': time.process_time()-start_cpu, 'wall_seconds': time.perf_counter()-start_wall,
                                  'archives_verified': True, 'complete': True})


if __name__ == '__main__':
    main()
