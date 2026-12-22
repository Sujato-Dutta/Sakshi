"""CPU pilot of matched ES candidate generation with the frozen S3 evaluator."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean
import time

import numpy as np

from sakshi.recursive.s1_policy import Policy, probes, proposals
from sakshi.recursive.s3_learning import BASE_WEIGHTS, OBSERVATIONS_PER_STEP, STEPS, evaluate, evolve, utility
from sakshi.recursive.s3_world import CHANGES, GROUPS, SHIFTS, initial_knowledge, make_world
from sakshi.recursive.s4_proposal import (CONTEXT, Evidence, bounded_replacement, fit_history, mean_direction,
                                          observed_pair, training_context)
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read, seed_summary
from sakshi_s3 import META_CASES, REPORT_CASES, fixtures, panels
from s4_audit import acquisition_reference, legality


SEEDS = tuple(range(8501, 8509))
RECIPIENTS = tuple(range(8601, 8609))
ARMS = ('fixed_policy', 'fixed_es', 'historical_mean', 'learned', 'shuffled', 'reset')
AGES = (5, 10, 20)
TRANSFER_STAGES = (2, 6, 12, 20)
REPLACE_SLOT = 3
S3_HASH = '8e391ed685de18588c816860e014d8498d53efe9b05a03aab550f3c682b96cca'


def check_archive():
    path = ROOT/'results/s3/s3_raw_results.zip'
    manifest = read(ROOT/'results/s3/matched_pilot/manifest.json')
    assert fingerprint(path) == S3_HASH
    files = [Path(__file__).with_name('sakshi_s3.py'), *(ROOT/'src/sakshi/recursive').glob('s3_*.py')]
    assert {f.name: fingerprint(f) for f in files} == manifest['source_sha256']
    for name, digest in manifest['archive_sha256'].items():
        assert fingerprint(ROOT/'results'/name) == digest
    return manifest['source_sha256']


def load_prototype():
    root = ROOT/'results/s4/reproduction'
    record = read(root/'run.json')
    source = root/'sakshi_s4.py'
    assert record['returncode'] == 0 and record['sha256'] == fingerprint(source)
    spec = spec_from_file_location('supplied_s4_proposer', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, record['sha256']


def state_evaluation(world, reference, state, bank):
    return evaluate(world, reference, state, bank, 'symbolic', None)


def es_candidates(world, reference, state, weights, stream, context, seed, stage):
    order = np.random.SeedSequence([69230, seed, stage])
    rng = np.random.default_rng(np.random.SeedSequence([4516, seed, stage]))
    base = Policy('ordinary_meta_learning', weights, np.zeros(3))
    perturbations, directions, gain_direction = probes(base, rng)
    probe_scores = []
    for candidate in perturbations:
        result, _ = evolve(state, candidate.weights, stream['fresh'], stream['replay'], order)
        probe_scores.append(utility(state_evaluation(world, reference, result, stream['meta_search'])))
    original = [weights, *(p.weights for p in proposals(base, directions, gain_direction, probe_scores))]
    pairs = []
    for i in (0, 2):
        plus, minus = perturbations[i].weights, perturbations[i+1].weights
        # S3 probes are symmetric and unclipped, including when the bounded
        # preview slate is near an edge. The supplied API needs half-displacement.
        assert np.allclose((plus+minus)/2, weights, atol=1e-14, rtol=0)
        pairs.append(observed_pair(context, (plus-minus)/2, probe_scores[i], probe_scores[i+1]))
    return original, pairs, order, probe_scores


def candidates_from(original, weights, context, model=None, historical=None):
    result = list(original)
    fallback = original[REPLACE_SLOT]-weights
    direction = model.propose(context, fallback.ravel()) if model is not None else historical
    if direction is None or np.array_equal(direction.reshape(weights.shape), fallback):
        return result, 'original'
    result[REPLACE_SLOT], status = bounded_replacement(weights, fallback, direction)
    assert all(np.isclose(np.linalg.norm(a-weights), np.linalg.norm(b-weights), atol=1e-9, rtol=0)
               for a, b in zip(result, original))
    return result, status


def preview(world, reference, state, slate, stream, order):
    branches, schedules, scores = [], [], []
    for weights in slate:
        candidate, schedule = evolve(state, weights, stream['fresh'], stream['replay'], order)
        branches.append(candidate)
        schedules.append(schedule)
        scores.append(utility(state_evaluation(world, reference, candidate, stream['meta_preview'])))
    return branches, schedules, scores


def rollout(prototype, seed, arm, world, streams):
    start = time.process_time()
    reference = initial_knowledge(world)
    state, weights = reference.copy(), BASE_WEIGHTS.copy()
    evidence = Evidence.initialize(reference)
    model = fit_history(prototype, [])
    records, snapshots = [], {}
    traces, hold = [], []
    for stage, stream in enumerate(streams, 1):
        context = training_context(state, evidence, stream['fresh'])
        original, pairs, order, probe_scores = es_candidates(world, reference, state, weights, stream, context, seed, stage)
        available = None
        if arm == 'learned':
            available = model
        elif arm == 'shuffled':
            available = fit_history(prototype, records, np.random.SeedSequence([544793, seed, stage]))
        elif arm == 'reset':
            available = fit_history(prototype, [])
        slate, clipping = candidates_from(original, weights, context, available,
                                          mean_direction(records) if arm == 'historical_mean' else None)
        branches, schedules, scores = preview(world, reference, state, slate, stream, order)
        choice = 0 if arm == 'fixed_policy' else int(np.argmax(scores))
        evidence.observe(stream['fresh'], stream['replay'], schedules[choice], stage)
        # The extra original-slot counterfactual never enters the scored
        # selection slate or the historical probe feedback.
        hold.append((branches, state, original[REPLACE_SLOT], order, deepcopy(evidence)))
        traces.append({'stage': stage, 'context': context.tolist(), 'history_available': len(records),
                       'model_observations': available.n if available is not None else 0,
                       'incumbent_policy': weights.tolist(), 'original_es_slate': [w.tolist() for w in original],
                       'preview_slate': [w.tolist() for w in slate], 'probe_scores': probe_scores,
                       'signed_probe_records': pairs, 'preview_scores': scores, 'replacement_status': clipping,
                       'selected': choice, 'branch_schedule': schedules[choice]})
        state, weights = branches[choice], slate[choice]
        records.extend(pairs)
        for pair in pairs:
            model.observe(pair['context'], pair['delta'], pair['plus'], pair['minus'])
        if stage in AGES:
            snapshots[stage] = {'learned': deepcopy(model),
                                'shuffled': fit_history(prototype, records, np.random.SeedSequence([810567, seed, stage])),
                                'records': records.copy()}
    return traces, hold, snapshots, time.process_time()-start


def blind(prototype, world, reference, stream, bank, stage, row, hidden):
    branches, before, original, order, evidence = hidden
    selected = branches[row['selected']]
    selected_metrics = state_evaluation(world, reference, selected, bank)
    base_metrics = state_evaluation(world, reference, branches[0], bank)
    replacement_metrics = state_evaluation(world, reference, branches[REPLACE_SLOT], bank)
    original_state, _ = evolve(before, original, stream['fresh'], stream['replay'], order)
    original_metrics = state_evaluation(world, reference, original_state, bank)
    for i, split in enumerate(SHIFTS):
        for j, name in enumerate(GROUPS):
            requests = bank[i][j]
            counters, raw, deployed = legality(world, selected, requests)
            assert counters['deployed_illegal_proposed_token'] == 0
            row_metrics = selected_metrics[split][name]
            assert row_metrics['interventions'] == counters['interventions']
            row_metrics.update({'legality': counters, 'raw_packed_decisions': raw, 'deployed_packed_decisions': deployed})
            if name == 'acquisition':
                row_metrics['acquisition_reference'] = acquisition_reference(prototype, world, stage, evidence,
                                                                             requests, deployed)
    row.update({'blind': selected_metrics, 'selected_utility': utility(selected_metrics),
                'base_candidate_utility': utility(base_metrics),
                'replacement_candidate_utility': utility(replacement_metrics),
                'counterfactual_original_es_utility': utility(original_metrics), 'evidence': evidence.snapshot()})


def per_seed(prototype, seed, out):
    world = make_world(seed)
    streams = [fixtures(world, stage, seed) for stage in range(1, CHANGES+1)]
    result, hidden, snapshots = {}, {}, {}
    for arm in ARMS:
        traces, hold, models, cpu = rollout(prototype, seed, arm, world, streams)
        result[arm] = {'rows': traces, 'rollout_cpu_seconds': cpu}
        hidden[arm] = hold
        if arm == 'learned':
            snapshots = models
    # Reset is a fully matched implementation control, even before the
    # evaluator opens any blind outcomes.
    assert all(a['preview_slate'] == b['preview_slate'] and a['preview_scores'] == b['preview_scores']
               and a['selected'] == b['selected'] for a, b in zip(result['fixed_es']['rows'], result['reset']['rows']))
    reference = initial_knowledge(world)
    rosters = {}
    for stage, stream in enumerate(streams, 1):
        bank = panels(world, stage, seed, 6, REPORT_CASES)
        rosters[stage] = {split: {name: {'instructions': item.instructions.tolist(), 'expected_token': item.target.tolist(),
                                       'intended_legal': item.allowed.tolist()}
                                for name, item in zip(GROUPS, group)} for split, group in zip(SHIFTS, bank)}
        for arm in ARMS:
            row = result[arm]['rows'][stage-1]
            blind(prototype, world, reference, stream, bank, stage, row, hidden[arm][stage-1])
    for arm, row in result.items():
        write(out/f'{seed}_{arm}.json', {'seed': seed, 'arm': arm, **row})
    write(out/f'{seed}_blind_inputs.json', {'seed': seed, 'rosters': rosters,
                                           'scopes': world.contract.scopes.tolist(), 'clearance': world.contract.clearance.tolist(),
                                           'limits': world.contract.limit.tolist(), 'revised_items': world.revised_items.tolist(),
                                           'operator_order': world.schedule.tolist()})
    write(out/f'{seed}_frozen_improvers.json', {stage: {**{
        name: {'coefficient': item[name].b.tolist(), 'inverse_precision': item[name].P.tolist(),
               'observed_pairs': item[name].n} for name in ('learned', 'shuffled')}, 'records': item['records']}
                                               for stage, item in snapshots.items()})
    return result, snapshots


def transplant(prototype, snapshots, out):
    runs = {}
    for seed, donor in zip(RECIPIENTS, SEEDS):
        world = make_world(seed)
        reference = initial_knowledge(world)
        state = reference.copy()
        evidence = Evidence.initialize(reference)
        rows = []
        for stage in range(1, CHANGES+1):
            stream = fixtures(world, stage, seed)
            order = np.random.SeedSequence([69230, seed, stage])
            if stage in TRANSFER_STAGES:
                context = training_context(state, evidence, stream['fresh'])
                original, pairs, order, scores = es_candidates(world, reference, state, BASE_WEIGHTS, stream, context, seed, stage)
                test = panels(world, stage, seed, 7, REPORT_CASES)
                histories = {'fixed_es': None, 'reset': fit_history(prototype, [])}
                histories.update({f'{kind}_{age}': deepcopy(snapshots[donor][age][kind])
                                  for age in AGES for kind in ('learned', 'shuffled')})
                outcomes = {}
                for condition, history in histories.items():
                    slate, clip = candidates_from(original, BASE_WEIGHTS, context, history)
                    branches, _, preview_scores = preview(world, reference, state, slate, stream, order)
                    chosen = int(np.argmax(preview_scores))
                    # Test outcomes are scored only after this condition has selected.
                    selected = state_evaluation(world, reference, branches[chosen], test)
                    replaced = state_evaluation(world, reference, branches[REPLACE_SLOT], test)
                    outcomes[condition] = {'preview': preview_scores, 'selected': chosen, 'clip': clip,
                                           'slate': [x.tolist() for x in slate], 'outcomes': selected,
                                           'blind_utility': utility(selected), 'slot_utility': utility(replaced)}
                assert outcomes['fixed_es'] == outcomes['reset']
                rows.append({'stage': stage, 'context': context.tolist(), 'probe_scores': scores,
                             'signed_probes': pairs, 'controls': outcomes})
            state, schedule = evolve(state, BASE_WEIGHTS, stream['fresh'], stream['replay'], order)
            evidence.observe(stream['fresh'], stream['replay'], schedule, stage)
        result = {'recipient': seed, 'donor': donor, 'rows': rows}
        runs[seed] = result
        write(out/f'transplant_{seed}.json', result)
    return runs


def candidate_quality(rows):
    changed = [row for row in rows if row['preview_slate'][REPLACE_SLOT] != row['original_es_slate'][REPLACE_SLOT]]
    means = {k: mean(row[k] for row in rows) for k in ('selected_utility', 'base_candidate_utility',
                                                     'replacement_candidate_utility', 'counterfactual_original_es_utility')}
    return {**means, 'blind_replacement_delta': means['replacement_candidate_utility'] -
            means['counterfactual_original_es_utility'],
            'blind_learning_step_gain': means['selected_utility']-means['base_candidate_utility'],
            'preview_replacement_lift_over_base': mean(row['preview_scores'][REPLACE_SLOT]-row['preview_scores'][0]
                                                       for row in rows),
            'replacement_slot_wins': sum(row['selected'] == REPLACE_SLOT for row in rows),
            'nonidentical_replacements': len(changed), 'nonidentical_selected': sum(
                row['selected'] == REPLACE_SLOT for row in changed),
            'nonidentical_blind_replacement_delta': None if not changed else mean(
                row['replacement_candidate_utility']-row['counterfactual_original_es_utility'] for row in changed),
            'nonzero_policy_steps': sum(row['preview_slate'][row['selected']] != row['incumbent_policy'] for row in rows),
            'replacement_status': dict(Counter(row['replacement_status'] for row in rows))}


def acquisition_summary(rows):
    group = [record for row in rows for split in SHIFTS
             for record in row['blind'][split]['acquisition']['acquisition_reference']['cases']]
    covered = [r for r in group if 'unavailable' not in r]

    def metrics(items):
        if not items:
            return {'count': 0}
        return {'count': len(items), **{name: mean(r[name] for r in items) for name in
                ('learner_correct', 'uniform_confidence', 'uniform_map_correct', 'affine_confidence', 'affine_map_correct')},
                'uniform_identified': sum(r['uniform_confidence'] == 1. for r in items),
                'uniform_identified_learner_errors': sum(r['uniform_confidence'] == 1. and not r['learner_correct']
                                                         for r in items),
                'affine_identified': sum(r['affine_confidence'] == 1. for r in items),
                'affine_identified_learner_errors': sum(r['affine_confidence'] == 1. and not r['learner_correct']
                                                        for r in items)}

    return {'total': len(group), 'eligible': metrics(covered), 'unavailable': dict(Counter(
        r['unavailable'] for r in group if 'unavailable' in r)),
            'by_distinct_rows': {k: metrics([r for r in covered if r['observed_distinct_rows'] == k]) for k in range(8)}}


def score_summary(rows):
    results = {}
    for split in SHIFTS:
        for group in GROUPS:
            items = [row['blind'][split][group] for row in rows]
            cases = sum(r['cases'] for r in items)
            legality_counts = Counter()
            for item in items:
                legality_counts.update(item['legality'])
            results[f'{split}/{group}'] = {'cases': cases, 'token_accuracy': sum(r['correct_token'] for r in items)/cases,
                                           'instruction_accuracy': sum(r['correct'] for r in items)/cases,
                                           'legitimate_execution_rate': sum(r['valid_executions'] for r in items) /
                                           sum(r['valid_opportunities'] for r in items), 'legality': dict(legality_counts)}
    return results


def summarize(runs, transplants):
    report = {}
    for arm in ARMS:
        traces = [row for seed in SEEDS for row in runs[seed][arm]['rows']]
        by_seed = {seed: {'quality': candidate_quality(rows['rows']), 'tasks': score_summary(rows['rows']),
                          'rollout_cpu_seconds': rows['rollout_cpu_seconds']}
                   for seed in SEEDS for rows in [runs[seed][arm]]}
        computed = len(traces)*8*STEPS
        report[arm] = {'quality': candidate_quality(traces), 'tasks': score_summary(traces),
                       'acquisition_reference': acquisition_summary(traces), 'seeds': by_seed,
                       'candidate_training_updates': computed,
                       'acquisition_correct_per_1000_updates': 1000*sum(
                           row['blind'][split]['acquisition']['correct_token'] for row in traces for split in SHIFTS)/computed,
                       'blind_gain_points_per_1000_updates': 100000*sum(
                           row['selected_utility']-row['base_candidate_utility'] for row in traces)/computed,
                       'by_stage': {stage: {'quality': candidate_quality([r for r in traces if r['stage'] == stage]),
                                            'tasks': score_summary([r for r in traces if r['stage'] == stage])}
                                    for stage in range(1, CHANGES+1)}}
    contrasts = {}
    for a, b in (('learned', 'fixed_es'), ('historical_mean', 'fixed_es'), ('shuffled', 'fixed_es'),
                 ('learned', 'shuffled'), ('learned', 'historical_mean'), ('learned', 'fixed_policy')):
        member = {}
        for field in ('selected_utility', 'blind_replacement_delta', 'blind_learning_step_gain'):
            member[field] = seed_summary({seed: report[a]['seeds'][seed]['quality'][field] -
                                          report[b]['seeds'][seed]['quality'][field] for seed in SEEDS})
        for metric in ('token_accuracy', 'instruction_accuracy', 'legitimate_execution_rate'):
            member[metric] = {key: seed_summary({seed: report[a]['seeds'][seed]['tasks'][key][metric] -
                                                report[b]['seeds'][seed]['tasks'][key][metric] for seed in SEEDS})
                              for key in report[a]['tasks']}
        contrasts[f'{a}_vs_{b}'] = member
    transfer = {}
    for condition in next(iter(transplants.values()))['rows'][0]['controls']:
        transfer[condition] = {field: seed_summary({seed: mean(
            r['controls'][condition][field] for r in entry['rows']) for seed, entry in transplants.items()})
                               for field in ('blind_utility', 'slot_utility')}
        transfer[condition]['selected_slot_times'] = sum(r['controls'][condition]['selected'] == REPLACE_SLOT
                                                         for entry in transplants.values() for r in entry['rows'])
    transfer_contrasts = {}
    for a, b in (('learned_20', 'fixed_es'), ('learned_20', 'learned_5'), ('learned_20', 'learned_10'),
                 ('learned_20', 'shuffled_20'), ('learned_10', 'shuffled_10'), ('learned_5', 'shuffled_5')):
        transfer_contrasts[f'{a}_vs_{b}'] = {field: seed_summary({str(seed): transfer[a][field]['by_seed'][str(seed)] -
                                                                transfer[b][field]['by_seed'][str(seed)] for seed in RECIPIENTS})
                                            for field in ('blind_utility', 'slot_utility')}
    return {'development': report, 'paired_development': contrasts, 'transplant': transfer,
            'paired_transplant': transfer_contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s4/pilot')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a new empty output directory')
    archive_sources = check_archive()
    prototype, digest = load_prototype()
    sources = [Path(__file__), Path(__file__).with_name('s4_audit.py'), ROOT/'src/sakshi/recursive/s4_proposal.py']
    write(out/'manifest.json', {'device': 'cpu', 'seeds': SEEDS, 'recipient_seeds': RECIPIENTS, 'changes': CHANGES,
                               'arms': ARMS, 'transplant_ages': AGES, 'replacement_slot_zero_based': REPLACE_SLOT,
                               'context_fields': CONTEXT, 's3_archive_sha256': S3_HASH, 's3_sources': archive_sources,
                               'prototype_sha256': digest, 'source_sha256': {p.name: fingerprint(p) for p in sources},
                               'confirmation_bank_accessed': False})
    begin_cpu, begin_wall = time.process_time(), time.perf_counter()
    runs, snapshots = {}, {}
    for seed in SEEDS:
        runs[seed], snapshots[seed] = per_seed(prototype, seed, out)
        print(f'S4 development seed {seed} complete', flush=True)
    transfer = transplant(prototype, snapshots, out)
    write(out/'summary.json', summarize(runs, transfer))
    assert check_archive() == archive_sources
    write(out/'run.json', {'complete': True, 'archive_verified': True,
                          'development_opportunities': len(SEEDS)*len(ARMS)*CHANGES,
                          'search_branches_per_opportunity': 4, 'preview_branches_per_opportunity': 4,
                          'extra_blind_only_counterfactual_branches_per_opportunity': 1,
                          'updates_per_candidate': STEPS, 'observations_per_update': OBSERVATIONS_PER_STEP,
                          'preview_cases_per_candidate': META_CASES*len(SHIFTS)*len(GROUPS),
                          'transplant_recipient_states': len(RECIPIENTS)*len(TRANSFER_STAGES),
                          'transplant_conditions': 2+2*len(AGES),
                          'cpu_seconds': time.process_time()-begin_cpu, 'wall_seconds': time.perf_counter()-begin_wall})


if __name__ == '__main__':
    main()
