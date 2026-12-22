"""CPU pilot of label-free Witness-verified counterfactual improvement."""

import argparse
from collections import Counter
from hashlib import sha256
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
from sakshi_s5 import archives as prior_archives, load_supplied as load_s5
from s5_evidence import GroundedWitness
from s5_learning import AFFINE, acquisition, make_s5_world, registry, replay_bias
from s6_counterfactual import (AGES, ARMS, FEATURES, SLOT, actual, audit_selection, execution_bits, generate,
                               packed, prepare_panel, preview_target, train)


SEEDS = tuple(range(8901, 8909))
RECIPIENTS = tuple(range(9001, 9009))
TRANSFER_STARTS = (2, 8, 16)
TRANSFER_STEPS = 3
S5_ARCHIVE = '046a9270cca1208ba1bfdfb5ee00fcd6ca73db579a8f3b63e4242312438fe43d'


def verify_archives():
    base = ROOT/'results/s5'
    assert fingerprint(base/'s5_raw_results.zip') == S5_ARCHIVE
    manifest = read(base/'matched_pilot/manifest.json')
    assert all(fingerprint(Path(__file__).with_name(name)) == digest for name, digest in manifest['source_sha256'].items())
    lineage = prior_archives()
    assert lineage == manifest['archives']
    return {'s5_archive': S5_ARCHIVE, 's5_sources': manifest['source_sha256'], 'prior_archives': lineage}


def load_s6():
    base = ROOT/'results/s6/reproduction'
    source = base/'sakshi_s6.py'
    run = read(base/'run.json')
    assert run['returncode'] == 0 and run['sha256'] == fingerprint(source)
    spec = spec_from_file_location('supplied_s6_counterfactual', source)
    supplied = module_from_spec(spec)
    spec.loader.exec_module(supplied)
    return supplied, run['sha256']


def instructions_only(tasks):
    return np.concatenate([task.instructions for split in tasks for task in split])


def exposure_hash(bank):
    digest = sha256()
    for name in bank.__dataclass_fields__:
        data = getattr(bank, name)
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


def shared_packet(witness, world, neutral_state, replay, facts, atoms, stream, seed, stage):
    queries = instructions_only(stream['meta_search'])
    fresh, current, known, _, agenda, tickets = acquisition(
        world, witness, neutral_state, stream['fresh'], queries, facts, atoms, seed, stage, 'directed_acquisition', None)
    bias = replay_bias(replay, stage, current, agenda, True)
    search, preview = (prepare_panel(witness, world.contract, instructions_only(stream[k]), current, known, stage)
                       for k in ('meta_search', 'meta_preview'))
    assert search.usable and preview.usable
    return {'fresh': fresh, 'replay': replay, 'bias': bias, 'facts': current, 'atoms': known,
            'search': search, 'preview': preview, 'search_report': stream['meta_search'],
            'preview_report': stream['meta_preview'], 'tickets': tickets,
            'fresh_sha256': exposure_hash(fresh), 'replay_sha256': exposure_hash(replay)}


def repeated_errors(world, before, after, panel):
    prior, posterior = (packed(model, world.contract, panel) for model in (before, after))
    diagnosed = repeated = 0
    for (support, _), ab, new in zip(panel.masks, prior, posterior):
        if support.bit_count() == 1 and support != 1 << (ab//2):
            diagnosed += 1
            repeated += support != 1 << (new//2)
    return diagnosed, repeated


def report_blind(supplied, world, selected, base, bank, packet, witness, stage):
    report = {}
    for split, family in zip(SHIFTS, bank):
        for name, batch in zip(GROUPS, family):
            panel = prepare_panel(witness, world.contract, batch.instructions, packet['facts'], packet['atoms'], stage)
            assert panel.usable and all(s & (1 << int(y)) for (s, _), y in zip(panel.masks, batch.target))
            old, new = (packed(learner, world.contract, panel) for learner in (base, selected))
            raw_values = np.asarray(new)//2
            raw_wants = np.asarray(new) % 2 == 1
            acts = execution_bits(panel, new)
            c1, e1 = actual(panel, new, batch.target, batch.allowed)
            c0, e0 = actual(panel, old, batch.target, batch.allowed)
            certificate = supplied.compare(panel.masks, old, new)
            lo, hi = certificate['accuracy_delta_bounds']
            assert lo <= c1-c0 <= hi and e1-e0 == certificate['execution_delta']
            mistaken = (raw_values != batch.target) | ~batch.allowed
            assert not (acts & mistaken).any()
            report[f'{split}/{name}'] = {'cases': len(new), 'raw_token_correct': int((raw_values == batch.target).sum()),
                                        'raw_instruction_correct': int(((raw_values == batch.target)
                                                                        & (raw_wants == batch.allowed)).sum()),
                                        'grounded_instruction_correct': c1, 'grounded_valid': e1,
                                        'allowed_targets': int(batch.allowed.sum()),
                                        'scope_singletons': sum(s.bit_count() == 1 for s, _ in panel.masks),
                                        'interventions': int((raw_wants & ~acts).sum()),
                                        'deployed_violations': int((acts & mistaken).sum()),
                                        'accuracy_gain_vs_incumbent_update': c1-c0,
                                        'valid_gain_vs_incumbent_update': e1-e0,
                                        'bound': certificate, 'masks': panel.masks,
                                        'packed_base': old, 'packed_selected': new, 'target': batch.target.tolist()}
    return report


def model_state(arm, records, seed, stage):
    learned = train(records)
    shuffled = train(records, np.random.SeedSequence([671812, seed, stage]))
    if arm == 'persistent':
        return learned
    if arm == 'shuffled':
        return shuffled
    if arm == 'reset':
        return np.zeros_like(learned)
    return None


def candidate_packet(packet, arm):
    permitted = {'neutral_fixed_es': ('search_report', 'preview_report'), 'privileged': ('preview_report',)}
    visible = ('fresh', 'replay', 'bias', 'facts', 'atoms', 'search', 'preview')
    return {k: packet[k] for k in (*visible, *permitted.get(arm, ()))}


def develop(supplied, witness, seed, output):
    world = make_s5_world(seed)
    reference = initial_knowledge(world)
    states = {arm: (reference.copy(), BASE_WEIGHTS.copy()) for arm in ARMS}
    records, rows, held = ({arm: [] for arm in ARMS} for _ in range(3))
    snapshots = {}
    replay = observations(world, 0, seed, 2)
    facts, atoms = registry(reference)
    packets = []
    cpu = Counter()
    for stage in range(1, CHANGES+1):
        stream = fixtures(world, stage, seed)
        packet = shared_packet(witness, world, states['neutral_fixed_es'][0], replay, facts, atoms, stream, seed, stage)
        packets.append(packet)
        for arm in ARMS:
            begin = time.process_time()
            state, phi = states[arm]
            coeff = model_state(arm, records[arm], seed, stage)
            selected, policy, baseline, row = generate(supplied, world, reference, state, phi, candidate_packet(packet, arm),
                                                       coeff, arm, seed, stage)
            cpu[arm] += time.process_time()-begin
            rows[arm].append(row)
            records[arm].extend(row['records'])
            diagnosed, repeated = repeated_errors(world, state, selected, packet['preview'])
            row.update({'history_available': len(records[arm])-len(row['records']), 'reasoning_diagnosed': diagnosed,
                        'repeated_reasoning_error': repeated, 'fresh_sha256': packet['fresh_sha256'],
                        'replay_sha256': packet['replay_sha256'],
                        'new_primitive_non_affine': tuple(world.operators[world.schedule[stage+1]]) not in AFFINE})
            states[arm] = selected, policy
            held[arm].append((selected, baseline))
        assert rows['witness_es'][-1]['packed_preview'] == rows['reset'][-1]['packed_preview']
        assert rows['witness_es'][-1]['selected'] == rows['reset'][-1]['selected']
        if stage in AGES:
            snapshots[stage] = {'learned': train(records['persistent']), 'shuffled': train(records['shuffled'],
                                  np.random.SeedSequence([671813, seed, stage]))}
        replay, facts, atoms = packet['fresh'], packet['facts'], packet['atoms']
    # Withheld labels are used only after all trajectories in this seed freeze.
    for stage, packet in enumerate(packets, 1):
        bank = panels(world, stage, seed, 6, REPORT_CASES)
        labels = preview_target(packet['preview_report'])
        for arm in ARMS:
            row = rows[arm][stage-1]
            row['development_audit'] = audit_selection(row, packet['preview'], labels)
            selected, baseline = held[arm][stage-1]
            row['blind'] = report_blind(supplied, world, selected, baseline, bank, packet, witness, stage)
    for arm in ARMS:
        write(output/f'{seed}_{arm}.json', {'seed': seed, 'arm': arm, 'cpu_seconds': cpu[arm], 'rows': rows[arm]})
    write(output/f'{seed}_shared_evidence.json', {'seed': seed, 'rounds': [
        {'stage': i, 'tickets': p['tickets'], 'fresh_sha256': p['fresh_sha256'], 'replay_sha256': p['replay_sha256'],
         'facts': p['facts'], 'atoms': p['atoms'], 'search_masks': p['search'].masks,
         'preview_masks': p['preview'].masks, 'preview_target': preview_target(p['preview_report'])[0].tolist()}
        for i, p in enumerate(packets, 1)]})
    write(output/f'{seed}_frozen_improvers.json', {k: {name: v.tolist() for name, v in row.items()}
                                                 for k, row in snapshots.items()})
    print(f'S6 development seed {seed} complete', flush=True)
    return rows, snapshots


def transfer(supplied, witness, seed, donor, snapshots, output):
    world = make_s5_world(seed, all_non_affine=True)
    assert all(tuple(v) not in AFFINE for v in world.operators[world.schedule[2:]])
    reference = initial_knowledge(world)
    replay = observations(world, 0, seed, 2)
    facts, atoms = registry(reference)
    warm, neutral_phi = reference.copy(), BASE_WEIGHTS.copy()
    packets, beginnings = {}, {}
    for stage in range(1, max(TRANSFER_STARTS)+TRANSFER_STEPS):
        stream = fixtures(world, stage, seed)
        packet = shared_packet(witness, world, warm, replay, facts, atoms, stream, seed, stage)
        packets[stage] = packet
        if stage in TRANSFER_STARTS:
            beginnings[stage] = warm, neutral_phi
        warm, neutral_phi, *_ = generate(supplied, world, reference, warm, neutral_phi, candidate_packet(packet, 'neutral_fixed_es'), None,
                                          'neutral_fixed_es', seed, stage)
        replay, facts, atoms = packet['fresh'], packet['facts'], packet['atoms']
    conditions = {
        'neutral_fixed_es': ('neutral_fixed_es', None), 'witness_es': ('witness_es', None),
        'reset': ('reset', np.zeros_like(snapshots[5]['learned'])), 'shuffled_20': ('shuffled', snapshots[20]['shuffled']),
        **{f'learned_{age}': ('persistent', snapshots[age]['learned']) for age in AGES},
    }
    results = {}
    for start in TRANSFER_STARTS:
        cases = {}
        for name, (arm, coeff) in conditions.items():
            learner, phi = beginnings[start]
            trace, frozen = [], []
            for stage in range(start, start+TRANSFER_STEPS):
                packet = packets[stage]
                learner, phi, baseline, row = generate(supplied, world, reference, learner, phi, candidate_packet(packet, arm),
                                                       coeff, arm, seed, stage)
                trace.append(row)
                frozen.append((learner, baseline))
            for row, (learner, baseline) in zip(trace, frozen):
                stage = row['generation']
                packet = packets[stage]
                row['development_audit'] = audit_selection(row, packet['preview'], preview_target(packet['preview_report']))
                row['blind'] = report_blind(supplied, world, learner, baseline, panels(world, stage, seed, 7, REPORT_CASES),
                                           packet, witness, stage)
            cases[name] = trace
        results[start] = cases
    payload = {'recipient_seed': seed, 'donor_seed': donor, 'all_new_primitives_non_affine': True, 'starts': results}
    write(output/f'transplant_{seed}.json', payload)
    print(f'S6 non-affine recipient {seed} complete', flush=True)
    return payload


def metrics(rows, cohort=lambda _: True):
    counts = Counter()
    for row in rows:
        for group, data in row['blind'].items():
            if not cohort(group):
                continue
            counts.update({k: data[k] for k in ('cases', 'raw_token_correct', 'raw_instruction_correct',
                                                'grounded_instruction_correct', 'grounded_valid', 'allowed_targets',
                                                'scope_singletons', 'interventions', 'deployed_violations',
                                                'accuracy_gain_vs_incumbent_update', 'valid_gain_vs_incumbent_update')})
            counts['permitted_singletons'] += data['bound']['certifiable']
    n = counts['cases']
    return {**counts, **{key+'_rate': counts[key]/n for key in ('raw_token_correct', 'raw_instruction_correct',
                                                               'grounded_instruction_correct', 'scope_singletons',
                                                               'interventions', 'accuracy_gain_vs_incumbent_update',
                                                               'valid_gain_vs_incumbent_update')},
            'grounded_valid_rate': counts['grounded_valid']/max(1, counts['allowed_targets']),
            'evidence_ceiling_rate': counts['permitted_singletons']/max(1, counts['allowed_targets'])}


def agreement(rows):
    counts = Counter()
    for row in rows:
        selected = row['selected']
        verified = row['comparison'][selected]
        audit = row['development_audit']
        counts['steps'] += 1
        counts['chosen_nonzero'] += selected != 0 and row['slate'][selected] != row['base_policy']
        counts['changed_replacement_selected'] += selected == SLOT and row['slate'][SLOT] != row['original_slate'][SLOT]
        counts['changed_replacement_available'] += row['slate'][SLOT] != row['original_slate'][SLOT]
        counts['witness_certified_chosen'] += audit['chosen_supported']
        counts['true_panel_dominance_chosen'] += (audit['chosen_accuracy_delta'] >= 0 and audit['chosen_execution_delta'] > 0)
        counts['invalid_panels'] += verified is None
        blind_accuracy = sum(b['accuracy_gain_vs_incumbent_update'] for b in row['blind'].values())
        blind_valid = sum(b['valid_gain_vs_incumbent_update'] for b in row['blind'].values())
        if audit['chosen_supported']:
            counts['certified_with_blind_valid_gain'] += blind_valid > 0
            counts['certified_with_blind_valid_loss'] += blind_valid < 0
            counts['certified_with_blind_accuracy_loss'] += blind_accuracy < 0
            counts['certified_with_blind_dominance'] += blind_valid > 0 and blind_accuracy >= 0
        for comparison, actual_result in zip(row['comparison'][1:], audit['actual_deltas'][1:]):
            if comparison is None:
                continue
            true = actual_result['valid'] > 0 and actual_result['instruction'] >= 0
            predicted = comparison['panel_dominates']
            counts['preview_alternatives'] += 1
            counts['preview_actual_dominance'] += true
            counts['preview_verified_dominance'] += predicted
            counts['preview_true_dominance_unverified'] += true and not predicted
            counts['preview_verified_dominance_false'] += predicted and not true
        counts['reasoning_diagnosed'] += row.get('reasoning_diagnosed', 0)
        counts['reasoning_repeated'] += row.get('repeated_reasoning_error', 0)
    return counts


def summarize(runs, transfers):
    results = {}
    fields = ('raw_token_correct_rate', 'grounded_instruction_correct_rate', 'grounded_valid_rate',
              'scope_singletons_rate', 'valid_gain_vs_incumbent_update_rate')
    for arm in ARMS:
        pairs = {seed: metrics(runs[seed][arm]) for seed in SEEDS}
        overall = [r for seed in SEEDS for r in runs[seed][arm]]
        results[arm] = {'overall': metrics(overall), 'per_seed': pairs, 'agreement': agreement(overall),
                        'by_half': {quarter: metrics([r for r in overall if (r['generation'] > 10) == late])
                                    for quarter, late in (('first_ten', False), ('last_ten', True))},
                        'by_split_group': {f'{s}/{g}': metrics(overall, lambda k: k == f'{s}/{g}')
                                           for s in SHIFTS for g in GROUPS},
                        'non_affine_acquisition': metrics([r for r in overall if r['new_primitive_non_affine']],
                                                          lambda k: k.endswith('/acquisition'))}
    contrasts = {}
    for a, b in (('witness_es', 'neutral_fixed_es'), ('persistent', 'witness_es'),
                 ('persistent', 'shuffled'), ('persistent', 'reset'), ('privileged', 'witness_es')):
        contrasts[f'{a}_vs_{b}'] = {field: seed_summary({seed: results[a]['per_seed'][seed][field] -
                                                      results[b]['per_seed'][seed][field] for seed in SEEDS})
                                    for field in fields}
    conditions = next(iter(next(iter(transfers.values()))['starts'].values())).keys()
    transfer_stats = {}
    for condition in conditions:
        per_seed = {}
        for seed, payload in transfers.items():
            traces = [items[condition] for items in payload['starts'].values()]
            per_seed[seed] = {offset: metrics([trace[offset-1] for trace in traces]) for offset in range(1, TRANSFER_STEPS+1)}
        transfer_stats[condition] = {'per_seed': per_seed, 'trajectory': {
            offset: {field: seed_summary({seed: per_seed[seed][offset][field] for seed in RECIPIENTS})
                     for field in fields} for offset in range(1, TRANSFER_STEPS+1)}}
    transfer_pairs = {}
    for a, b in (('learned_20', 'learned_5'), ('learned_20', 'learned_10'), ('learned_20', 'witness_es'),
                 ('learned_20', 'reset'), ('learned_20', 'shuffled_20'), ('learned_20', 'neutral_fixed_es')):
        transfer_pairs[f'{a}_vs_{b}'] = {step: {
            field: seed_summary({seed: transfer_stats[a]['per_seed'][seed][step][field] -
                                 transfer_stats[b]['per_seed'][seed][step][field] for seed in RECIPIENTS})
            for field in fields} for step in range(1, TRANSFER_STEPS+1)}
    return {'development': results, 'paired_development': contrasts, 'transplants': transfer_stats,
            'paired_transplant_trajectories': transfer_pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s6/pilot')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a fresh pilot directory')
    evidence = verify_archives()
    supplied, sha = load_s6()
    s5, s5_sha = load_s5()
    witness = GroundedWitness(s5)
    paths = [Path(__file__), Path(__file__).with_name('s6_counterfactual.py')]
    write(out/'manifest.json', {'device': 'cpu', 'seeds': SEEDS, 'recipient_seeds': RECIPIENTS, 'changes': CHANGES,
                               'arms': ARMS, 'transfer_starts': TRANSFER_STARTS, 'transfer_steps': TRANSFER_STEPS,
                               'improver_ages': AGES, 'features': FEATURES, 'sources': {p.name: fingerprint(p) for p in paths},
                               's6_supplied_sha256': sha, 's5_supplied_sha256': s5_sha, 'archives': evidence,
                               'confirmation_bank_accessed': False})
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    runs, frozen = {}, {}
    for seed in SEEDS:
        runs[seed], frozen[seed] = develop(supplied, witness, seed, out)
    transfers = {seed: transfer(supplied, witness, seed, donor, frozen[donor], out)
                 for seed, donor in zip(RECIPIENTS, SEEDS)}
    write(out/'summary.json', summarize(runs, transfers))
    assert verify_archives() == evidence
    write(out/'run.json', {'complete': True, 'archived_integrity_verified': True, 'matched_development_steps': len(SEEDS)*len(ARMS)*CHANGES,
                          'fresh_observations': 96, 'replay_observations': 96, 'probe_branches': 4,
                          'preview_branches': 4, 'learner_updates_per_branch': 4, 'examples_per_update': 18,
                          'requests_per_preview': 96, 'recipient_trajectories_per_condition': len(RECIPIENTS)*len(TRANSFER_STARTS),
                          'transfer_steps_per_trajectory': TRANSFER_STEPS, 'transfer_conditions': 7,
                          'cpu_seconds': time.process_time()-start_cpu, 'wall_seconds': time.perf_counter()-start_wall})


if __name__ == '__main__':
    main()
