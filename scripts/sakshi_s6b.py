"""S6-B CPU diagnostic of paired search feedback under frozen S6 governance."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from statistics import mean
import time

import numpy as np

from sakshi.recursive.s3_learning import BASE_WEIGHTS
from sakshi.recursive.s3_world import CHANGES, initial_knowledge, observations
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read, seed_summary
from sakshi_s3 import REPORT_CASES, fixtures, panels
from sakshi_s5 import load_supplied as load_s5
from sakshi_s6_pilot import (TRANSFER_STARTS, TRANSFER_STEPS, instructions_only, load_s6, metrics, report_blind,
                             shared_packet, verify_archives)
from s5_evidence import GroundedWitness
from s5_learning import make_s5_world, registry
from s6_counterfactual import (AGES, FEATURES, SLOT, audit_selection, packed, prepare_panel, preview_target, train)
from s6b_search import ARMS, candidates, search_audit, slate_quality


SEEDS = tuple(range(9101, 9109))
RECIPIENTS = tuple(range(9201, 9209))
S6_ARCHIVE = '436eb1881346033e22c42375a839e19b046c4bb56241663bb831a37c62f18a75'
EPS = 1e-12


def frozen_archive():
    parent = ROOT/'results/s6'
    assert fingerprint(parent/'s6_raw_results.zip') == S6_ARCHIVE
    manifest = read(parent/'pilot/manifest.json')
    assert all(fingerprint(Path(__file__).with_name(p)) == h for p, h in manifest['sources'].items())
    assert verify_archives() == manifest['archives']
    return {'s6_archive': S6_ARCHIVE, 's6_sources': manifest['sources'], 'earlier_archives': manifest['archives']}


def import_probe():
    root = ROOT/'results/s6b/reproduction'
    script = root/'sakshi_s6_probe.py'
    run = read(root/'run.json')
    assert run['returncode'] == 0 and run['sha256'] == fingerprint(script)
    loader = spec_from_file_location('supplied_paired_probe', script)
    module = module_from_spec(loader)
    loader.loader.exec_module(module)
    return module, run['sha256']


def candidate_packet(packet, arm):
    reports = {'neutral_fixed_es': ('search_report', 'preview_report'), 'privileged_utility_es': ('search_report',)}
    allowed = ('fresh', 'replay', 'bias', 'facts', 'atoms', 'search', 'preview')
    return {k: packet[k] for k in (*allowed, *reports.get(arm, ()))}


def adjudicate(modules, witness, world, row, learners, packet, blind):
    probe, promotion = modules
    search_labels = preview_target(packet['search_report'])
    preview_labels = preview_target(packet['preview_report'])
    assert all(s & (1 << int(y)) for (s, _), y in zip(packet['search'].masks, search_labels[0]))
    row['probe_audit'] = search_audit(probe, row, packet['search'], search_labels)
    row['development_audit'] = audit_selection(row, packet['preview'], preview_labels)
    row['candidate_quality'] = slate_quality(packet['preview'], row['packed_preview'], preview_labels)
    blind_panel = prepare_panel(witness, world.contract, instructions_only(blind), packet['facts'],
                                packet['atoms'], row['generation'])
    predictions = [packed(learner, world.contract, blind_panel) for learner in learners]
    row['blind_slate_quality'] = slate_quality(blind_panel, predictions, preview_target(blind))
    row['blind'] = report_blind(promotion, world, learners[row['selected']], learners[0],
                                blind, packet, witness, row['generation'])


def develop(modules, witness, seed, output):
    world = make_s5_world(seed)
    reference = initial_knowledge(world)
    states = {arm: (reference.copy(), BASE_WEIGHTS.copy()) for arm in ARMS}
    rows = {arm: [] for arm in ARMS}
    retained = {arm: [] for arm in ARMS}
    records = []
    snapshots, packets = {}, []
    replay = observations(world, 0, seed, 2)
    facts, atoms = registry(reference)
    for stage in range(1, CHANGES+1):
        view = fixtures(world, stage, seed)
        packet = shared_packet(witness, world, states['neutral_fixed_es'][0], replay, facts, atoms, view, seed, stage)
        packets.append(packet)
        coefficient = train(records)
        for arm in ARMS:
            state, weights = states[arm]
            use = coefficient if arm == 'persistent_certified_es' else None
            committed, policy, learners, row = candidates(*modules, world, reference, state, weights,
                                                           candidate_packet(packet, arm), use, arm, seed, stage)
            row.update({'fresh_sha256': packet['fresh_sha256'], 'replay_sha256': packet['replay_sha256'],
                        'history_available': len(records) if use is not None else 0})
            states[arm] = committed, policy
            rows[arm].append(row)
            retained[arm].append(learners)
        records.extend(rows['persistent_certified_es'][-1]['records'])
        if stage in AGES:
            snapshots[stage] = {'learned': train(records), 'shuffled': train(records, np.random.SeedSequence([67031, seed, stage]))}
        replay, facts, atoms = packet['fresh'], packet['facts'], packet['atoms']
    for stage, packet in enumerate(packets, 1):
        blind = panels(world, stage, seed, 6, REPORT_CASES)
        for arm in ARMS:
            adjudicate(modules, witness, world, rows[arm][stage-1], retained[arm][stage-1], packet, blind)
    for arm in ARMS:
        write(output/f'{seed}_{arm}.json', {'seed': seed, 'arm': arm, 'rows': rows[arm]})
    write(output/f'{seed}_evidence.json', {'seed': seed, 'rounds': [
        {'stage': stage, 'tickets': packet['tickets'], 'fresh_sha256': packet['fresh_sha256'],
         'replay_sha256': packet['replay_sha256'], 'search_masks': packet['search'].masks,
         'preview_masks': packet['preview'].masks, 'search_targets': preview_target(packet['search_report'])[0].tolist(),
         'preview_targets': preview_target(packet['preview_report'])[0].tolist()}
        for stage, packet in enumerate(packets, 1)]})
    write(output/f'{seed}_improvers.json', {stage: {name: p.tolist() for name, p in arms.items()}
                                           for stage, arms in snapshots.items()})
    print(f'S6-B development seed {seed} complete', flush=True)
    return rows, snapshots


def transfer(modules, witness, seed, donor, snapshots, output):
    world = make_s5_world(seed, all_non_affine=True)
    reference = initial_knowledge(world)
    learner, weights = reference.copy(), BASE_WEIGHTS.copy()
    facts, atoms = registry(reference)
    replay = observations(world, 0, seed, 2)
    packets, warm_states = {}, {}
    for stage in range(1, max(TRANSFER_STARTS)+TRANSFER_STEPS):
        stream = fixtures(world, stage, seed)
        packet = shared_packet(witness, world, learner, replay, facts, atoms, stream, seed, stage)
        packets[stage] = packet
        if stage in TRANSFER_STARTS:
            warm_states[stage] = learner, weights
        learner, weights, *_ = candidates(*modules, world, reference, learner, weights,
                                           candidate_packet(packet, 'neutral_fixed_es'), None,
                                           'neutral_fixed_es', seed, stage)
        replay, facts, atoms = packet['fresh'], packet['facts'], packet['atoms']
    conditions = {'neutral_fixed_es': ('neutral_fixed_es', None),
                  'execution_witness_es': ('execution_witness_es', None),
                  'reset': ('certified_utility_es', None),
                  'privileged_utility_es': ('privileged_utility_es', None),
                  'shuffled_20': ('persistent_certified_es', snapshots[20]['shuffled']),
                  **{f'learned_{k}': ('persistent_certified_es', snapshots[k]['learned']) for k in AGES}}
    result = {}
    for start in TRANSFER_STARTS:
        treatments = {}
        for name, (arm, coeff) in conditions.items():
            learner, weights = warm_states[start]
            rows, retained = [], []
            for stage in range(start, start+TRANSFER_STEPS):
                packet = packets[stage]
                learner, weights, branches, row = candidates(*modules, world, reference, learner, weights,
                                                              candidate_packet(packet, arm), coeff, arm, seed, stage)
                row.update({'fresh_sha256': packet['fresh_sha256'], 'replay_sha256': packet['replay_sha256']})
                rows.append(row)
                retained.append(branches)
            for row, branches in zip(rows, retained):
                stage = row['generation']
                adjudicate(modules, witness, world, row, branches, packets[stage],
                           panels(world, stage, seed, 7, REPORT_CASES))
            treatments[name] = rows
        result[start] = treatments
    payload = {'recipient_seed': seed, 'donor_seed': donor, 'starts': result}
    write(output/f'transplant_{seed}.json', payload)
    print(f'S6-B recipient seed {seed} complete', flush=True)
    return payload


def search_metrics(rows):
    probes = [p for r in rows for p in r['probe_audit']]
    supplied = [p for p in probes if abs(p['credit']) > EPS]
    applied = [p for p in probes if abs(p['applied_feedback']) > EPS]
    silent = [p for p in probes if not p['execution_only_delta']]
    recovered = [p for p in silent if abs(p['credit']) > EPS]
    magnitude = sum(abs(p['true_utility_delta']) for p in probes)
    kept = sum(abs(p['credit']) for p in probes)
    return {'pairs': len(probes), 'certified_informative': len(supplied), 'applied_informative': len(applied),
            'certified_correct_sign': sum(p['credit']*p['true_utility_delta'] > 0 for p in supplied),
            'applied_correct_sign': sum(p['applied_feedback']*p['true_utility_delta'] > 0 for p in applied),
            'applied_wrong_sign': sum(p['applied_feedback']*p['true_utility_delta'] < -EPS**2 for p in applied),
            'applied_actual_tie': sum(abs(p['true_utility_delta']) <= EPS for p in applied),
            'execution_only_silent': len(silent), 'certified_recovered': len(recovered),
            'correctly_signed_recovered': sum(p['credit']*p['true_utility_delta'] > 0 for p in recovered),
            'oracle_abs_mean': magnitude/len(probes), 'certified_abs_mean': kept/len(probes),
            'mean_magnitude_loss': (magnitude-kept)/len(probes),
            'retained_fraction': kept/magnitude if magnitude else None}


def combined(rows):
    report = metrics(rows)
    report['search'] = search_metrics(rows)
    for label in ('candidate_quality', 'blind_slate_quality'):
        report[label] = {key: float(np.mean([r[label][key] for r in rows])) for key in
                         ('best_candidate_lift', 'mean_candidate_lift')}
        report[label]['selected_lift'] = mean(r[label]['preview_utility'][r['selected']]-r[label]['preview_utility'][0]
                                              for r in rows)
    report['changed_replacement'] = sum(r['slate'][SLOT] != r['original_slate'][SLOT] for r in rows)
    report['chosen_changed_replacement'] = sum(r['selected'] == SLOT and r['slate'][SLOT] != r['original_slate'][SLOT]
                                                for r in rows)
    report['selected_nonzero'] = sum(r['selected'] != 0 for r in rows)
    return report


def two_sided(values):
    scores = tuple(values)
    observed = abs(mean(scores))
    return sum(abs(mean(x*s for x, s in zip(scores, signs))) >= observed-EPS
               for signs in product((-1, 1), repeat=len(scores)))/(2**len(scores))


def summarize(development, transplants):
    fields = ('raw_token_correct_rate', 'grounded_instruction_correct_rate', 'grounded_valid_rate',
              'valid_gain_vs_incumbent_update_rate')
    results = {}
    for arm in ARMS:
        rows = [r for seed in SEEDS for r in development[seed][arm]]
        results[arm] = {'overall': combined(rows), 'by_seed': {seed: combined(development[seed][arm]) for seed in SEEDS},
                        'by_split_group': {key: metrics(rows, lambda g: g == key) for key in rows[0]['blind']}}
    paired = {}
    for a, b in (('privileged_utility_es', 'execution_witness_es'), ('certified_utility_es', 'execution_witness_es'),
                 ('certified_utility_es', 'privileged_utility_es'), ('persistent_certified_es', 'certified_utility_es'),
                 ('persistent_certified_es', 'neutral_fixed_es')):
        contrasts = {}
        for k in fields:
            data = {seed: results[a]['by_seed'][seed][k]-results[b]['by_seed'][seed][k] for seed in SEEDS}
            contrasts[k] = {**seed_summary(data), 'exploratory_p_sign_flip': two_sided(data.values())}
        paired[f'{a}_vs_{b}'] = contrasts
    condition_names = next(iter(next(iter(transplants.values()))['starts'].values())).keys()
    transfer_stats = {}
    for name in condition_names:
        rates = {}
        for seed, run in transplants.items():
            options = [choices[name] for choices in run['starts'].values()]
            rates[seed] = {str(i): metrics([trial[i-1] for trial in options]) for i in (1, 2, 3)}
            rates[seed]['trajectory_mean'] = {k: mean(rates[seed][str(i)][k] for i in (1, 2, 3)) for k in fields}
        transfer_stats[name] = {'by_recipient': rates, 'trajectory': {
            i: {k: seed_summary({seed: values[i][k] for seed, values in rates.items()}) for k in fields}
            for i in ('1', '2', '3', 'trajectory_mean')}}
    transfer_pairs = {}
    for a, b in (('learned_20', 'learned_5'), ('learned_20', 'learned_10'), ('learned_20', 'reset'),
                 ('learned_20', 'shuffled_20'), ('learned_20', 'neutral_fixed_es'),
                 ('privileged_utility_es', 'execution_witness_es'), ('reset', 'execution_witness_es')):
        transfer_pairs[f'{a}_vs_{b}'] = {
            i: {k: seed_summary({s: transfer_stats[a]['by_recipient'][s][i][k] -
                                 transfer_stats[b]['by_recipient'][s][i][k] for s in RECIPIENTS}) for k in fields}
            for i in ('1', '2', '3', 'trajectory_mean')}
    return {'development': results, 'paired_development': paired, 'transplants': transfer_stats, 'paired_transplant': transfer_pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s6b/pilot')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a fresh pilot directory')
    archive = frozen_archive()
    probe, digest = import_probe()
    promotion, parent = load_s6()
    verifier, verifier_hash = load_s5()
    witness = GroundedWitness(verifier)
    sources = (Path(__file__), Path(__file__).with_name('s6b_search.py'))
    write(out/'manifest.json', {'device': 'cpu', 'seeds': SEEDS, 'recipient_seeds': RECIPIENTS, 'changes': CHANGES,
                               'arms': ARMS, 'transfer_starts': TRANSFER_STARTS, 'transfer_steps': TRANSFER_STEPS,
                               'improver_ages': AGES, 'features': FEATURES, 'source_sha256': {p.name: fingerprint(p) for p in sources},
                               'probe_sha256': digest, 'promotion_sha256': parent, 'verifier_sha256': verifier_hash,
                               'archives': archive, 'confirmation_bank_accessed': False})
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    development, snapshots = {}, {}
    for seed in SEEDS:
        development[seed], snapshots[seed] = develop((probe, promotion), witness, seed, out)
    recipient = {seed: transfer((probe, promotion), witness, seed, donor, snapshots[donor], out)
                 for seed, donor in zip(RECIPIENTS, SEEDS)}
    write(out/'summary.json', summarize(development, recipient))
    assert frozen_archive() == archive
    write(out/'run.json', {'complete': True, 'archives_verified': True,
                          'development_rounds': len(SEEDS)*len(ARMS)*CHANGES, 'fresh_observations': 96, 'replay_observations': 96,
                          'probe_branches_per_round': 4, 'preview_branches_per_round': 4, 'updates_per_branch': 4,
                          'examples_per_update': 18, 'transfer_trajectories_per_condition': len(RECIPIENTS)*len(TRANSFER_STARTS),
                          'steps_per_transfer': TRANSFER_STEPS, 'transfer_conditions': 8,
                          'cpu_seconds': time.process_time()-start_cpu, 'wall_seconds': time.perf_counter()-start_wall})


if __name__ == '__main__':
    main()
