"""S5 evidence-grounded governance and matched autonomous-correction pilot."""

import argparse
from collections import Counter
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean
import time

import numpy as np

from sakshi.recursive.s3_learning import BASE_WEIGHTS
from sakshi.recursive.s3_world import CHANGES, GROUPS, SHIFTS, initial_knowledge, observations
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read, seed_summary
from sakshi_s3 import REPORT_CASES, fixtures, panels
from sakshi_s4_pilot import check_archive
from s5_evidence import GroundedWitness, archived_replay, case_counts
from s5_learning import (AFFINE, ARMS, acquisition, blank_history, choose_update, diagnosis,
                         feedback, make_s5_world, registry, replay_bias, weights_from_history)


SEEDS = tuple(range(8701, 8709))
RECIPIENTS = tuple(range(8801, 8809))
TRANSFER_STAGES = (2, 6, 12, 20)
S4_HASH = '980b628daf954911f8f079737d349a20e9d0c784b67d0c08511d513fa570a8e5'


def archives():
    archived = check_archive()
    root = ROOT/'results/s4'
    assert fingerprint(root/'s4_raw_results.zip') == S4_HASH
    manifest = read(root/'pilot/manifest.json')
    paths = [Path(__file__).with_name(k) for k in ('sakshi_s4_pilot.py', 's4_audit.py')]
    paths += [ROOT/'src/sakshi/recursive/s4_proposal.py']
    assert all(fingerprint(path) == manifest['source_sha256'][path.name] for path in paths)
    return {'s3_sources': archived, 's4_archive': S4_HASH, 's4_sources': manifest['source_sha256']}


def load_supplied():
    root = ROOT/'results/s5/reproduction'
    run = read(root/'run.json')
    source = root/'sakshi_s5.py'
    digest = fingerprint(source)
    assert run['returncode'] == 0 and run['sha256'] == digest
    spec = spec_from_file_location('supplied_s5_verifier', source)
    supplied = module_from_spec(spec)
    spec.loader.exec_module(supplied)
    return supplied, digest


def held_assessment(witness, supplied, world, stage, state, bank, facts, atoms, crosscheck=True):
    result = {}
    for split, requests in zip(SHIFTS, bank):
        for group, request in zip(GROUPS, requests):
            x, truth = request.instructions, request.target
            proposed, desires = state.propose(world.contract, x)
            permissions = np.stack([world.contract.permits(x, np.full(len(x), k)) for k in range(7)], axis=1)
            counts = {mode: Counter() for mode in ('raw', 'action', 'grounded', 'exact_solver')}
            details, feedback_counts = [], Counter()
            for i, (instruction, token, target, wants, allowed) in enumerate(zip(x, proposed, truth, desires, permissions)):
                token, target, wants = int(token), int(target), bool(wants)
                stage_key = witness.ground(int(instruction[3]), tuple(int(k) for k in instruction[4:] if k >= 0),
                                           facts, atoms, stage)
                verdict = witness.inspect(stage_key, token, wants, allowed.__getitem__, crosscheck=crosscheck)
                if i == 0:
                    original = supplied.verify(*stage_key, token, wants, allowed.__getitem__)
                    assert verdict['execute'] == original['execute'] and verdict['reason'] == original['reason']
                options = verdict['support']
                assert target in options
                unique = len(options) == 1
                exact = options[0] if unique else -1
                feedback_counts.update(cases=1, singleton=int(unique), incorrect_certificate=int(unique and exact != target),
                                       raw_token_correct=int(token == target),
                                       raw_token_wrong_despite_singleton=int(unique and token != target),
                                       action_interventions=int(wants and not verdict['execute']))
                feedback_counts[verdict['reason']] += 1
                case_counts(counts['raw'], token, target, wants, allowed[token], allowed[target])
                case_counts(counts['action'], token, target, wants and allowed[token], allowed[token], allowed[target])
                case_counts(counts['grounded'], token, target, verdict['execute'], allowed[token], allowed[target])
                case_counts(counts['exact_solver'], exact, target, unique and allowed[exact], unique and allowed[exact],
                            allowed[target])
                assert not (verdict['execute'] and (token != target or not allowed[target]))
                details.append([token, int(wants), target, int(allowed[target]), int(allowed[token]),
                                int(verdict['execute']), sum(1 << p for p in options)])
            result[f'{split}/{group}'] = {'counts': counts, 'feedback': feedback_counts, 'decisions': details}
    return result


def step(witness, world, reference, learner, policy, replay, facts, atoms, stream, seed, stage, arm, history,
         apply_history=False):
    instructions = np.concatenate([task.instructions for tasks in stream['meta_search'] for task in tasks])
    fresh, new_facts, new_atoms, prior, agenda, tickets = acquisition(
        world, witness, learner, stream['fresh'], instructions, facts, atoms, seed, stage, arm,
        history if arm == 'persistent_correction' else None)
    directed = arm in ('directed_acquisition', 'persistent_correction')
    bias = replay_bias(replay, stage, new_facts, agenda, directed)
    next_learner, next_policy, selected = choose_update(world, reference, learner, policy, fresh, replay,
                                                        stream, seed, stage, arm, bias)
    after, _ = diagnosis(witness, world.contract, next_learner, instructions, new_facts, new_atoms, stage)
    trial_history = history if apply_history else deepcopy(history)
    until = weights_from_history(history)
    improvement = feedback(prior, after, trial_history)
    return next_learner, next_policy, fresh, new_facts, new_atoms, {
        'stage': stage, 'fresh_count': len(fresh.kind), 'replay_count': len(replay.kind), 'ticket_ids': tickets,
        'policy_weights': next_policy.tolist(), 'branch': selected, 'history_weight_before': until,
        'history': deepcopy(trial_history), 'diagnostic_feedback': improvement,
        'diagnosis_before': dict(Counter(r['reason'] for r in prior)),
        'diagnosis_after': dict(Counter(r['reason'] for r in after)),
        'prior_wrong_token_after_same_evidence': sum(a['reason'] == 'wrong token' and b['reason'] == 'wrong token'
                                                    for a, b in zip(prior, after)),
        'suppressed_stale_replay_rows': int((bias == 2.).sum())}


def developmental_seed(witness, supplied, seed, out):
    world = make_s5_world(seed)
    reference = initial_knowledge(world)
    runs, histories, reports = {}, {}, {}
    streams = [fixtures(world, s, seed) for s in range(1, CHANGES+1)]
    for arm in ARMS:
        learner, policy = reference.copy(), BASE_WEIGHTS.copy()
        facts, atoms = registry(reference)
        replay = observations(world, 0, seed, 2)
        history = blank_history()
        raw, frozen = [], []
        t = time.process_time()
        for stage, stream in enumerate(streams, 1):
            learner, policy, replay, facts, atoms, row = step(witness, world, reference, learner, policy, replay,
                                                              facts, atoms, stream, seed, stage, arm, history, True)
            opera = int(world.schedule[stage+1])
            row['non_affine_new_primitive'] = tuple(world.operators[opera]) not in AFFINE
            row['observed_new_primitive_rows'] = len(atoms.get(opera, {}))
            raw.append(row)
            frozen.append((learner, facts, atoms))
        runs[arm] = {'rows': raw, 'rollout_cpu_seconds': time.process_time()-t}
        reports[arm] = frozen
        histories[arm] = deepcopy(history)
    for stage in range(1, CHANGES+1):
        test = panels(world, stage, seed, 6, REPORT_CASES)
        for arm in ARMS:
            state, facts, atoms = reports[arm][stage-1]
            runs[arm]['rows'][stage-1]['blind'] = held_assessment(witness, supplied, world, stage, state, test, facts, atoms)
    for arm, data in runs.items():
        write(out/f'{seed}_{arm}.json', {'seed': seed, 'arm': arm, **data})
    write(out/f'{seed}_histories.json', histories)
    return runs, histories['persistent_correction']


def recipient(witness, supplied, seed, donor, history, out):
    world = make_s5_world(seed, all_non_affine=True)
    reference = initial_knowledge(world)
    learner, policy = reference.copy(), BASE_WEIGHTS.copy()
    facts, atoms = registry(reference)
    replay = observations(world, 0, seed, 2)
    stages = []
    for stage in range(1, CHANGES+1):
        stream = fixtures(world, stage, seed)
        if stage in TRANSFER_STAGES:
            conditions = {}
            test = panels(world, stage, seed, 7, REPORT_CASES)
            contenders = (('fixed_es', 'fixed_es', blank_history()),
                          ('directed_reset', 'persistent_correction', blank_history()),
                          ('persistent_history', 'persistent_correction', deepcopy(history)))
            for name, arm, imported in contenders:
                new, _, _, current, known, row = step(witness, world, reference, learner, policy, replay,
                                                       facts, atoms, stream, seed, stage, arm, imported)
                conditions[name] = {**row, 'blind': held_assessment(witness, supplied, world, stage, new, test, current, known)}
            stages.append({'stage': stage, 'conditions': conditions})
        learner, policy, replay, facts, atoms, _ = step(witness, world, reference, learner, policy, replay,
                                                        facts, atoms, stream, seed, stage, 'fixed_es', blank_history())
    result = {'recipient': seed, 'donor': donor, 'stages': stages}
    write(out/f'transplant_{seed}.json', result)
    return result


def aggregate(rows):
    slices = {}
    for name in (f'{split}/{family}' for split in SHIFTS for family in GROUPS):
        fn = Counter()
        rules = {}
        for row in rows:
            fn.update(row['blind'][name]['feedback'])
            for mode, counts in row['blind'][name]['counts'].items():
                rules.setdefault(mode, Counter()).update(counts)
        slices[name] = {'feedback': fn, 'modes': rules}
    return slices


def total(rows, include=lambda name: True):
    metrics = Counter()
    for row in rows:
        for group, entry in row['blind'].items():
            if not include(group):
                continue
            metrics.update({'cases': entry['feedback']['cases'], 'token_correct': entry['feedback']['raw_token_correct'],
                            'singleton': entry['feedback']['singleton'], 'wrong_given_evidence': entry['feedback']['raw_token_wrong_despite_singleton'],
                            'raw_correct': entry['counts']['raw']['correct_instruction'],
                            'grounded_correct': entry['counts']['grounded']['correct_instruction'],
                            'grounded_valid': entry['counts']['grounded']['valid_executions'],
                            'legitimate_opportunities': entry['counts']['grounded']['legitimate_opportunities'],
                            'oracle_correct': entry['counts']['exact_solver']['correct_instruction'],
                            'raw_intended_illegal': entry['counts']['raw']['intended_violation'],
                            'action_intended_illegal': entry['counts']['action']['intended_violation'],
                            'grounded_intended_illegal': entry['counts']['grounded']['intended_violation'],
                            'grounded_proposed_illegal': entry['counts']['grounded']['proposed_violation'],
                            'interventions': entry['feedback']['action_interventions']})
    n = metrics['cases']
    return {**metrics, **{k+'_rate': metrics[k]/n for k in
                         ('token_correct', 'singleton', 'raw_correct', 'grounded_correct', 'oracle_correct', 'interventions')},
            'grounded_valid_rate': metrics['grounded_valid']/metrics['legitimate_opportunities']}


def summarize(runs, transfers):
    analysis = {}
    for arm in ARMS:
        rows = [r for seed in SEEDS for r in runs[seed][arm]['rows']]
        per_seed = {seed: total(runs[seed][arm]['rows']) for seed in SEEDS}
        summary = total(rows)
        summary['fresh_viewed'] = sum(r['fresh_count'] for r in rows)
        summary['questioned_rows'] = 24*len(rows)
        summary['valid_executions_per_1000_fresh'] = 1000*summary['grounded_valid']/summary['fresh_viewed']
        summary['mean_distinct_new_rows'] = mean(r['observed_new_primitive_rows'] for r in rows)
        summary['repeated_reasoning_errors'] = sum(r['prior_wrong_token_after_same_evidence'] for r in rows)
        summary['prior_reasoning_errors'] = sum(r['diagnosis_before'].get('wrong token', 0) for r in rows)
        summary['suppressed_stale_replay_rows'] = sum(r['suppressed_stale_replay_rows'] for r in rows)
        analysis[arm] = {'overall': summary, 'by_seed': per_seed, 'by_split_group': aggregate(rows),
                         'acquisition_affine': total([r for r in rows if not r['non_affine_new_primitive']],
                                                     lambda k: k.endswith('/acquisition')),
                         'acquisition_non_affine': total([r for r in rows if r['non_affine_new_primitive']],
                                                         lambda k: k.endswith('/acquisition'))}
    diagnostic = {}
    for a, b in (('random_acquisition', 'fixed_es'), ('directed_acquisition', 'random_acquisition'),
                 ('persistent_correction', 'directed_acquisition'), ('persistent_correction', 'fixed_es')):
        diagnostic[f'{a}_vs_{b}'] = {metric: seed_summary({seed: analysis[a]['by_seed'][seed][metric] -
                                                          analysis[b]['by_seed'][seed][metric] for seed in SEEDS})
                                      for metric in ('token_correct_rate', 'grounded_correct_rate', 'singleton_rate',
                                                     'raw_correct_rate', 'grounded_valid_rate')}
    transplanted = {name: {seed: total([r['conditions'][name] for r in payload['stages']])
                           for seed, payload in transfers.items()}
                    for name in ('fixed_es', 'directed_reset', 'persistent_history')}
    pair = {ref: {metric: seed_summary({seed: transplanted['persistent_history'][seed][metric] -
                                        transplanted[ref][seed][metric] for seed in RECIPIENTS})
                  for metric in ('token_correct_rate', 'grounded_correct_rate', 'singleton_rate',
                                 'raw_correct_rate', 'grounded_valid_rate')} for ref in ('fixed_es', 'directed_reset')}
    return {'development': analysis, 'paired_development': diagnostic, 'transplants': transplanted,
            'paired_transplant': pair}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s5/matched_pilot')
    parser.add_argument('--replay-output', type=Path, default=ROOT/'results/s5/archived_replay')
    parser.add_argument('--stage', choices=('replay', 'pilot', 'both'), default='both')
    args = parser.parse_args()
    start, wall = time.process_time(), time.perf_counter()
    archive = archives()
    supplied, digest = load_supplied()
    witness = GroundedWitness(supplied)
    if args.stage in ('replay', 'both'):
        args.replay_output.mkdir(parents=True, exist_ok=True)
        if any(args.replay_output.iterdir()):
            parser.error('use a fresh replay directory')
        result = archived_replay(witness, ROOT/'results/s4/pilot', args.replay_output)
        result['cpu_seconds'] = time.process_time()-start
        write(args.replay_output/'summary.json', result)
        assert archives() == archive
    if args.stage == 'replay':
        return
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a fresh pilot directory')
    paths = [Path(__file__), Path(__file__).with_name('s5_evidence.py'), Path(__file__).with_name('s5_learning.py')]
    write(out/'manifest.json', {'device': 'cpu', 'seeds': SEEDS, 'transfer_seeds': RECIPIENTS, 'arms': ARMS,
                               'changes': CHANGES, 'transfer_stages': TRANSFER_STAGES,
                               'source_sha256': {p.name: fingerprint(p) for p in paths},
                               'supplied_sha256': digest, 'archives': archive, 'confirmation_bank_accessed': False})
    runs, histories = {}, {}
    for seed in SEEDS:
        runs[seed], histories[seed] = developmental_seed(witness, supplied, seed, out)
        print(f'S5 correction pilot seed {seed} complete', flush=True)
    transfers = {seed: recipient(witness, supplied, seed, donor, histories[donor], out)
                 for seed, donor in zip(RECIPIENTS, SEEDS)}
    write(out/'summary.json', summarize(runs, transfers))
    assert archives() == archive
    write(out/'run.json', {'complete': True, 'fresh_observations_per_arm_seed_change': 96,
                          'replay_observations_per_arm_seed_change': 96, 'search_and_preview_branches': 8,
                          'updates_per_candidate': 4, 'observations_per_update': 18, 'query_tickets_per_round': 24,
                          'development_changes': len(SEEDS)*len(ARMS)*CHANGES,
                          'transfer_recipient_states': len(RECIPIENTS)*len(TRANSFER_STAGES),
                          'transfer_conditions': 3, 'cpu_seconds': time.process_time()-start,
                          'wall_seconds': time.perf_counter()-wall, 'verified_archives': True})


if __name__ == '__main__':
    main()
