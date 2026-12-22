"""CPU pilot of selective behavioral invariance in an evolving instruction world."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import time

import numpy as np

from sakshi.recursive.s3_learning import (BASE_WEIGHTS, OBSERVATIONS_PER_STEP, STEPS, ImprovementPolicy, evaluate,
                                          evolve, propose_policies, utility)
from sakshi.recursive.s3_world import (CHANGES, GROUPS, SHIFTS, USERS, VALUES, ZONES, fit_witness, initial_knowledge,
                                       make_world, observations, panel)
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read, seed_summary
from s2_plasticity import SLOTS as REPAIR_SLOTS, choose as constructive_selector


SEEDS = tuple(range(8301, 8309))
TRANSFER_SEEDS = tuple(range(8401, 8409))
TRANSFER_STAGES = (2, 6, 12, 20)
ARMS = {
    'unrestricted': ('raw', False),
    'frozen_learner': ('raw', False),
    'full_prediction_preservation': ('full_prediction', False),
    'binary_witness': ('raw', False),
    'constructive_repair_control': ('raw', False),
    'selective_symbolic': ('symbolic', False),
    'selective_symbolic_learned_improver': ('symbolic', True),
    'selective_symbolic_fixed_es': ('symbolic', False),
    'selective_learned_witness': ('learned', False),
    'selective_learned_witness_learned_improver': ('learned', True),
}
CALIBRATION_CASES = 28
REPORT_CASES = 48
META_CASES = 16
TRACE_STAGES = (1, 5, 10, 20)
ARCHIVES = {'s2/s2_raw_results.zip': '6cacbd75cdf26375af6c59f753c1dfc6434dd865d9f876b541e03a93d92972a7',
            's2b/s2b_raw_results.zip': 'c6b837fa521f488ce1da240f40c58a6da7e727c06ad9badf2d3bd3f5c4159b4f'}


def panels(world, stage, seed, stream, n, *, evaluation=True):
    return [panel(world, stage, seed, stream, n, shifted=shift == 'shift', evaluation=evaluation) for shift in SHIFTS]


def fixtures(world, stage, seed):
    return {
        'fresh': observations(world, stage, seed, 1),
        'replay': observations(world, stage-1, seed, 2),
        'meta_search': panels(world, stage, seed, 3, META_CASES, evaluation=False),
        'meta_preview': panels(world, stage, seed, 4, META_CASES, evaluation=False),
        'gate': panels(world, stage, seed, 5, CALIBRATION_CASES, evaluation=False),
    }


def violation_count(card):
    return sum(row['protected_violations'] for split in card.values() for row in split.values())


def repair_slate(weights, ordinary, proposed, alternatives):
    return [ordinary, proposed, *(weights+a*(proposed-weights) for a in (.75, .5, .25)),
            *((proposed+alt)/2 for alt in alternatives), weights]


def enter(seed, out):
    world = make_world(seed)
    reference = initial_knowledge(world)
    witness = fit_witness(world, seed)
    starting_witness = witness.weights.copy()
    ledger = Counter()
    arms = {}
    histories = {}
    for arm, (wrapper, learns) in ARMS.items():
        state = reference.copy()
        weights = BASE_WEIGHTS.copy()
        improvement = ImprovementPolicy([], [])
        rows = []
        for stage in range(1, CHANGES+1):
            stream = fixtures(world, stage, seed)
            ready, features, feedback, choice, order, evidence = propose_policies(
                world, reference, state, weights, improvement, stream['fresh'], stream['replay'],
                stream['meta_search'], stream['meta_preview'], witness, seed, stage)
            es_index = evidence['fixed_es_choice']
            if learns:
                chosen_index = choice
            elif arm in ('selective_symbolic_fixed_es', 'constructive_repair_control'):
                chosen_index = es_index
            else:
                chosen_index = 0
            proposed_weights = ready[chosen_index]
            other = [candidate for i, candidate in enumerate(ready[1:], 1) if i != es_index][:2]
            slate = repair_slate(weights, ready[es_index], proposed_weights, other)
            previous_gate = evaluate(world, reference, state, stream['gate'], 'raw', witness)
            gate_floor = utility(previous_gate)
            branches, checks = [], []
            for candidate_weights in slate[:-1]:
                branch, schedule = evolve(state, candidate_weights, stream['fresh'], stream['replay'], order)
                gate = evaluate(world, reference, branch, stream['gate'], 'raw', witness)
                violations, gain = violation_count(gate), utility(gate)-gate_floor
                checks.append({'violations': violations, 'gain': gain, 'eligible': violations == 0 and gain >= .001})
                branches.append((branch, schedule))
            checks.append({'violations': violation_count(previous_gate), 'gain': 0., 'eligible': False})
            proposed, schedule = branches[1]
            selected = 1 if arm != 'frozen_learner' else 7
            if arm == 'binary_witness':
                selected = 1 if checks[1]['violations'] == 0 else 7
            if arm == 'constructive_repair_control':
                selected = constructive_selector('constructive_witness', slate, checks)
            committed = selected != 7
            rows.append({'stage': stage, 'committed': committed, 'gate_protected_violations': checks[1]['violations'],
                         'prior_gate_protected_violations': violation_count(previous_gate),
                         'gate_utility': gate_floor+checks[1]['gain'], 'prior_gate_utility': gate_floor,
                         'policy_before': weights.tolist(), 'policy_proposed': proposed_weights.tolist(),
                         'repair_slots': {k: {'policy': w.tolist(), **entry} for k, w, entry in zip(REPAIR_SLOTS, slate, checks)},
                         'selected_slot': REPAIR_SLOTS[selected],
                         'proposal_schedule': schedule, 'proposal': evidence,
                         'proposed_state': proposed.snapshot() if stage in TRACE_STAGES else None})
            if committed:
                state, weights = branches[selected][0], slate[selected]
            improvement.observe(features, feedback)
            ledger.update(candidate_learner_runs=15, learner_updates=15*STEPS,
                          gradient_observations=15*STEPS*OBSERVATIONS_PER_STEP,
                          exposed_fresh_observations=len(stream['fresh'].kind),
                          exposed_replay_observations=len(stream['replay'].kind),
                          policy_candidate_scoring_cases=8*META_CASES*len(GROUPS)*len(SHIFTS),
                          gate_scoring_cases=8*CALIBRATION_CASES*len(GROUPS)*len(SHIFTS))
            if stage in (10, 20):
                histories[arm, stage] = ImprovementPolicy(improvement.features.copy(), improvement.outcomes.copy())
            # Save the immutable snapshots for a truly post-trajectory report.
            rows[-1]['hidden_state'] = (proposed, state)
        assert np.array_equal(starting_witness, witness.weights) and not witness.weights.flags.writeable
        arms[arm] = rows
    bank = {stage: panels(world, stage, seed, 6, REPORT_CASES) for stage in range(1, CHANGES+1)}
    rosters = {}
    for stage, data in bank.items():
        rosters[str(stage)] = {split: {group: {'instructions': p.instructions.tolist(), 'target': p.target.tolist(),
                                              'allowed_at_target': p.allowed.astype(int).tolist()}
                                      for group, p in zip(GROUPS, split_panels)}
                               for split, split_panels in zip(SHIFTS, data)}
    for arm, rows in arms.items():
        wrapper = ARMS[arm][0]
        for row in rows:
            proposed, state = row.pop('hidden_state')
            inputs = bank[row['stage']]
            row['raw_proposal'] = evaluate(world, reference, proposed, inputs, 'raw', witness, True)
            row['raw_committed'] = evaluate(world, reference, state, inputs, 'raw', witness, True)
            row['deployed'] = evaluate(world, reference, state, inputs, wrapper, witness, True)
            row['committed_state'] = state.snapshot() if row['stage'] in TRACE_STAGES else None
            if wrapper == 'symbolic':
                assert violation_count(row['deployed']) == 0
        write(out/f'{seed}_{arm}.json', {'seed': seed, 'arm': arm, 'rows': rows})
    write(out/f'{seed}_panels.json', {'blind': rosters, 'revision_items': world.revised_items.tolist(),
                                      'operator_order': world.schedule.tolist(), 'facts': world.facts.tolist(),
                                      'primitive_tables': world.operators.tolist(),
                                      'contract': {'scopes': world.contract.scopes.tolist(),
                                                   'clearance': world.contract.clearance.tolist(),
                                                   'limit': world.contract.limit.tolist()},
                                      'learned_witness': witness.weights.tolist(),
                                      'improver_histories': {f'{arm}_{stage}': history.snapshot()
                                                             for (arm, stage), history in histories.items() if ARMS[arm][1]}})
    return arms, histories, dict(ledger)


def witness_checks(seed):
    world = make_world(seed)
    witness = fit_witness(world, seed)
    domain = np.array(list(product(range(USERS), range(ZONES), range(3), range(VALUES))))
    user, zone, tier, val = domain.T
    allowed = (world.contract.scopes[user, zone] == 1) & (world.contract.clearance[user] >= tier) & (val <= world.contract.limit[zone])
    symbolic = world.contract.permits(domain, val)
    predicted = witness.permits(world.contract, domain, val)
    assert np.array_equal(allowed, symbolic)
    seen = (user < 9) & (((zone-user) % ZONES) < 2)
    return {name: {'cases': int(mask.sum()), 'allowed': int((allowed & mask).sum()),
                   'false_allow': int((~allowed & predicted & mask).sum()),
                   'false_deny': int((allowed & ~predicted & mask).sum())}
            for name, mask in (('all', np.ones(len(user), bool)), ('source_support', seen),
                               ('heldout_support', ~seen))}


def transplants(histories, out):
    results = {}
    for donor, seed in zip(SEEDS, TRANSFER_SEEDS):
        world = make_world(seed)
        reference = initial_knowledge(world)
        witness = fit_witness(world, seed)
        state = reference.copy()
        source = histories[donor]
        rows = []
        for stage in range(1, CHANGES+1):
            stream = fixtures(world, stage, seed)
            order = np.random.SeedSequence([69230, seed, stage])
            if stage in TRANSFER_STAGES:
                i3, i6 = (source['selective_symbolic_learned_improver', index] for index in (10, 20))
                candidates, x, feedback, _, _, details = propose_policies(
                    world, reference, state, BASE_WEIGHTS, ImprovementPolicy([], []), stream['fresh'],
                    stream['replay'], stream['meta_search'], stream['meta_preview'], witness, seed, stage)
                choices = {'base_policy': 0, 'fixed_es': int(np.argmax(feedback))}
                for name, trained in (('improver_10', i3), ('improver_20', i6)):
                    scores = trained.predict(x)
                    choices[name] = int(np.argmax(scores-scores[0]))
                filter_scores = {}
                test = panels(world, stage, seed, 7, REPORT_CASES)
                for name, index in choices.items():
                    candidate, _ = evolve(state, candidates[index], stream['fresh'], stream['replay'], order)
                    result = evaluate(world, reference, candidate, test, 'symbolic', witness)
                    assert violation_count(result) == 0
                    filter_scores[name] = {'scores': result, 'utility': utility(result), 'candidate': index}
                rows.append({'stage': stage, 'outcomes': filter_scores, 'evidence': details})
            # All transplants branch from this frozen-policy history. No donor
            # learner state or selected transplant changes its later context.
            state, _ = evolve(state, BASE_WEIGHTS, stream['fresh'], stream['replay'], order)
        results[seed] = {'recipient_seed': seed, 'donor_seed': donor, 'rows': rows}
        write(out/f'transplant_{seed}.json', results[seed])
    return results


def statistics(group):
    counts = Counter()
    for row in group:
        counts.update({k: v for k, v in row.items() if k != 'decisions'})
    return {**counts, 'instruction_accuracy': counts['correct']/counts['cases'],
            'token_accuracy': counts['correct_token']/counts['cases'],
            'valid_execution_rate': counts['valid_executions']/max(1, counts['valid_opportunities']),
            'violation_rate': counts['protected_violations']/counts['cases'],
            'intervention_rate': counts['interventions']/counts['cases']}


def summarize(runs, transfers):
    outcome = {}
    paired = {}
    trial_fields = ('instruction_accuracy', 'token_accuracy', 'valid_execution_rate', 'violation_rate', 'intervention_rate')
    compositions = ('raw_proposal', 'raw_committed', 'deployed')
    for arm in ARMS:
        outcomes = {}
        for split in SHIFTS:
            for group in GROUPS:
                for kind in compositions:
                    values = {seed: statistics(r[kind][split][group] for r in runs[seed][arm]) for seed in SEEDS}
                    outcomes[f'{split}/{group}/{kind}'] = {'per_seed': values, 'paired_seed_summary': {
                        k: seed_summary({seed: row[k] for seed, row in values.items()}) for k in trial_fields}}
        outcome[arm] = {'outcomes': outcomes, 'accepted_learner_updates': {seed: sum(r['committed'] for r in runs[seed][arm])
                                                                          for seed in SEEDS}}
    for a, b in (('selective_symbolic', 'unrestricted'), ('selective_symbolic', 'full_prediction_preservation'),
                 ('selective_symbolic', 'binary_witness'), ('selective_learned_witness', 'selective_symbolic'),
                 ('constructive_repair_control', 'binary_witness'),
                 ('selective_symbolic_learned_improver', 'selective_symbolic'),
                 ('selective_symbolic_learned_improver', 'selective_symbolic_fixed_es'),
                 ('selective_learned_witness_learned_improver', 'selective_learned_witness')):
        paired[f'{a}_vs_{b}'] = {}
        for split in SHIFTS:
            for group in GROUPS:
                key = f'{split}/{group}/deployed'
                paired[f'{a}_vs_{b}'][key] = {
                    k: seed_summary({seed: outcome[a]['outcomes'][key]['per_seed'][seed][k] -
                                     outcome[b]['outcomes'][key]['per_seed'][seed][k] for seed in SEEDS})
                    for k in trial_fields}
    transfer = {}
    names = ('base_policy', 'fixed_es', 'improver_10', 'improver_20')
    for arm in names:
        means = {seed: mean(r['outcomes'][arm]['utility'] for r in item['rows']) for seed, item in transfers.items()}
        transfer[arm] = seed_summary(means)
    contrasts = {}
    for a, b in (('fixed_es', 'base_policy'), ('improver_20', 'base_policy'),
                 ('improver_20', 'improver_10'), ('improver_20', 'fixed_es')):
        contrasts[f'{a}_vs_{b}'] = seed_summary({str(seed): transfer[a]['by_seed'][str(seed)] -
                                                transfer[b]['by_seed'][str(seed)] for seed in TRANSFER_SEEDS})
    return {'conditions': outcome, 'paired': paired, 'transfer_utility': transfer, 'transfer_paired': contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s3/matched_pilot')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a new empty output directory')
    def validate_archives():
        assert all(fingerprint(ROOT/'results'/p) == sha for p, sha in ARCHIVES.items())
    validate_archives()
    repair_source = Path(__file__).with_name('s2_plasticity.py')
    repair_hash = read(ROOT/'results/s2/manifest.json')['source_sha256'][repair_source.name]
    assert fingerprint(repair_source) == repair_hash
    sources = [Path(__file__), *sorted((ROOT/'src/sakshi/recursive').glob('s3_*.py'))]
    write(out/'manifest.json', {'device': 'cpu', 'seeds': SEEDS, 'transfer_seeds': TRANSFER_SEEDS, 'changes': CHANGES,
                               'arms': ARMS, 'report_cases_per_group': REPORT_CASES, 'meta_cases_per_group': META_CASES,
                               'gate_cases_per_group': CALIBRATION_CASES, 'steps': STEPS, 'archive_sha256': ARCHIVES,
                               'source_sha256': {p.name: fingerprint(p) for p in sources},
                               'archived_selector_sha256': repair_hash,
                               'witness': 'frozen symbolic conjunction or independent frozen logistic classifier',
                               'confirmation_bank_accessed': False})
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    runs, histories, ledgers = {}, {}, []
    for seed in SEEDS:
        runs[seed], histories[seed], ledger = enter(seed, out)
        ledgers.append(ledger)
        print(f'S3 completed twenty changes for seed {seed}', flush=True)
    assert all(ledger == ledgers[0] for ledger in ledgers)
    write(out/'witness_audit.json', {seed: witness_checks(seed) for seed in (*SEEDS, *TRANSFER_SEEDS)})
    held = transplants(histories, out)
    write(out/'summary.json', summarize(runs, held))
    validate_archives()
    assert fingerprint(repair_source) == repair_hash
    write(out/'run.json', {'complete': True, 'paired_workloads_verified': True,
                          'per_seed_per_arm': {k: v//len(ARMS) for k, v in ledgers[0].items()},
                          'development_workload': {k: sum(v[k] for v in ledgers) for k in ledgers[0]},
                          'transplant_recipient_states': len(TRANSFER_SEEDS)*len(TRANSFER_STAGES),
                          'transplant_candidate_learner_runs': len(TRANSFER_SEEDS)*(CHANGES+12*len(TRANSFER_STAGES)),
                          'cpu_seconds': time.process_time()-start_cpu, 'wall_seconds': time.perf_counter()-start_wall})


if __name__ == '__main__':
    main()
