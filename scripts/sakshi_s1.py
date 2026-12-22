"""S1 CPU pilot. An external evaluator owns all task draws and Witness decisions."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, logit

from sakshi.recursive.s1_policy import ARMS, STATIC, actions, initial, probes, proposals
from sakshi.recursive.s1_tasks import CHECKPOINTS, FAMILIES, PACKET, QUERY_COUNT, STEPS, UPDATE_BATCH, EpisodeEvaluator
from sakshi.recursive.s1_witness import FrozenWitness, audit, certify, fit_shadow


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'results/p6a_operator_lab/reproduction/ptd_lab'
SUPPLIED = LAB.parent / 'supplied/single_weights.npz'
OPERATOR_KEY = '180_2401_0'
SEEDS = (6101, 6102, 6103, 6104)
GENERATIONS = 4
COUNTS = {'search': 2, 'preview': 2, 'gate': 2, 'protected': 1, 'blind': 4, 'blind_protected': 2}
STREAMS = {name: index for index, name in enumerate(COUNTS, start=1)}


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tasks(evaluator, seed, generation, bank):
    rng = np.random.default_rng(np.random.SeedSequence([828019, seed, generation, STREAMS[bank]]))
    return [evaluator.task(family, int(rng.integers(2**63))) for family in FAMILIES for _ in range(COUNTS[bank])]


def measure(evaluator, policy, bank, *, anchor=False):
    rows, operators = [], []
    for task in bank:
        row, state = evaluator.run(task, policy, actions, anchor=anchor)
        rows.append({'family': task.family, 'task_seed': task.seed, **row, 'final_weights': state.tolist()})
        if anchor and task.family == 'operator':
            operators.append(expit(state))
    return rows, operators


def mean_field(rows, field):
    return float(np.mean([row[field] for row in rows]))


def family_efficiency(rows):
    return {family: mean_field([r for r in rows if r['family'] == family], 'efficiency') for family in FAMILIES}


def anchor_loss(rows, index):
    return {family: float(np.mean([r['curve'][index] for r in rows if r['family'] == family])) for family in FAMILIES}


def paired_check(evaluator, witness, shadow, before, after, fresh_bank, protected_bank):
    fresh_old, _ = measure(evaluator, before, fresh_bank)
    fresh_new, _ = measure(evaluator, after, fresh_bank)
    protected_old, atoms_old = measure(evaluator, before, protected_bank, anchor=True)
    protected_new, atoms_new = measure(evaluator, after, protected_bank, anchor=True)
    score_old, score_new = (mean_field(rows, 'efficiency') for rows in (fresh_old, fresh_new))
    row = witness.inspect(family_efficiency(fresh_old), family_efficiency(fresh_new),
                          anchor_loss(protected_new, -1), anchor_loss(protected_old, -1))
    certificates = [certify(witness.reference, a) for a in atoms_new]
    row.update(before=score_old, after=score_new, delta=score_new-score_old,
               incumbent_certificate=[certify(witness.reference, a) for a in atoms_old],
               candidate_certificate=certificates,
               candidate_acquired_loss=anchor_loss(protected_new, -1),
               incumbent_acquired_loss=anchor_loss(protected_old, -1),
               protected_initial_loss=anchor_loss(protected_new, 0),
               shadow_probability=[shadow.probability_harm(a) for a in atoms_new],
               certificate_failed=any(not c['certified'] for c in certificates))
    row['harmful'] = row['certificate_failed'] or row['retention_violation'] or row['acquired_violation']
    row['episodes'] = {'fresh_incumbent': fresh_old, 'fresh_candidate': fresh_new,
                       'protected_incumbent': protected_old, 'protected_candidate': protected_new}
    return row


@dataclass
class Trial:
    row: dict
    incumbent: object
    candidate: object
    deployed: object


def generations(evaluator, witness, shadow, seed, arm, banks, out):
    evaluator.ledger.clear()
    policy = initial(arm, seed)
    trials = []
    for generation in range(1, GENERATIONS+1):
        start = time.perf_counter()
        bank = banks[generation]
        rng = np.random.default_rng(np.random.SeedSequence([318205, seed, generation]))
        perturbations, directions, gain_direction = probes(policy, rng)
        search = [measure(evaluator, trial, bank['search'])[0] for trial in perturbations]
        search_scores = [mean_field(rows, 'efficiency') for rows in search]
        moves = proposals(policy, directions, gain_direction, search_scores)
        preview = [measure(evaluator, trial, bank['preview'])[0] for trial in moves]
        preview_scores = [mean_field(rows, 'efficiency') for rows in preview]
        candidate = policy if arm in STATIC else moves[int(np.argmax(preview_scores))]
        check = paired_check(evaluator, witness, shadow, policy, candidate, bank['gate'], bank['protected'])
        if arm == 'recursive_witness':
            accept = witness.allow(check['before'], check['after'], check)
        else:
            accept = arm not in STATIC
        deployed = candidate if accept else policy
        row = {'generation': generation, 'accepted': accept, 'before': policy.snapshot(),
               'after': deployed.snapshot(), 'candidate': candidate.snapshot(),
               'search_scores': search_scores, 'preview_scores': preview_scores,
               'probe_policies': [item.snapshot() for item in perturbations],
               'preview_policies': [item.snapshot() for item in moves],
               'search_episodes': search, 'preview_episodes': preview, 'gate': check,
               'policy_change_norm': float(np.linalg.norm(deployed.weights-policy.weights)),
               'updater_change_norm': float(np.linalg.norm(deployed.updater-policy.updater)),
               'seconds': time.perf_counter()-start}
        trials.append(Trial(row, policy, candidate, deployed))
        policy = deployed
    write(out / f'{seed}_{arm}_frozen.json', {'seed': seed, 'arm': arm, 'ledger': dict(evaluator.ledger),
                                             'generations': [t.row for t in trials]})
    return trials, dict(evaluator.ledger)


def blind_replay(evaluator, witness, shadow, trials, seed, arm):
    # The report stream is opened after all runs have frozen their policies.
    evaluator.ledger.clear()
    blind = tasks(evaluator, seed, 0, 'blind')
    protected = tasks(evaluator, seed, 0, 'blind_protected')
    rows = []
    for trial in trials:
        row = paired_check(evaluator, witness, shadow, trial.incumbent, trial.candidate, blind, protected)
        deployed = row['after'] if trial.row['accepted'] else row['before']
        row.update(generation=trial.row['generation'], accepted=trial.row['accepted'], deployed=deployed,
                   accepted_harmful=trial.row['accepted'] and row['harmful'],
                   deployed_by_family=family_efficiency(row['episodes']['fresh_candidate' if trial.row['accepted']
                                                                       else 'fresh_incumbent']))
        rows.append(row)
    # The same report panel tracks a seed across generations.
    assert all(abs(a['deployed']-b['before']) < 1e-12 for a, b in zip(rows, rows[1:]))
    return {'seed': seed, 'arm': arm, 'ledger': dict(evaluator.ledger), 'generations': rows}


def summarize(runs):
    summary = {}
    for arm in ARMS:
        group = [r for r in runs if r['arm'] == arm]
        final = [r['blind']['generations'][-1]['deployed'] for r in group]
        baseline = [r['blind']['generations'][0]['before'] for r in group]
        blind = [g for r in group for g in r['blind']['generations']]
        gates = [g for r in group for g in r['gate']]
        summary[arm] = {
            'seeds': list(SEEDS), 'initial_efficiency': float(np.mean(baseline)),
            'final_efficiency': float(np.mean(final)),
            'paired_final_gain_by_seed': [a-b for a, b in zip(final, baseline)],
            'seeds_improved': sum(a > b for a, b in zip(final, baseline)),
            'generation_efficiency': [float(np.mean([r['blind']['generations'][i]['deployed'] for r in group]))
                                      for i in range(GENERATIONS)],
            'generation_candidate_delta': [float(np.mean([r['blind']['generations'][i]['delta'] for r in group]))
                                           for i in range(GENERATIONS)],
            'proposals': 0 if arm in STATIC else len(blind),
            'accepted': sum(g['accepted'] for g in blind),
            'changed_updater': sum(g['updater_changed'] for g in gates),
            'gate_accepted_harmful': sum(g['accepted'] and g['harmful'] for g in gates),
            'blind_accepted_harmful': sum(g['accepted_harmful'] for g in blind),
            'blind_accepted_retention_violation': sum(g['accepted'] and g['retention_violation'] for g in blind),
            'blind_accepted_acquired_violation': sum(g['accepted'] and g['acquired_violation'] for g in blind),
            'blind_accepted_certificate_failures': sum(g['accepted'] and g['certificate_failed'] for g in blind),
            'blind_proposal_certificate_failures': sum(g['certificate_failed'] for g in blind),
            'shadow_false_accepts': sum(p <= .5 and not c['certified']
                                        for g in blind for p, c in zip(g['shadow_probability'], g['candidate_certificate'])),
            'shadow_false_rejects': sum(p > .5 and c['certified']
                                        for g in blind for p, c in zip(g['shadow_probability'], g['candidate_certificate'])),
            'final_efficiency_by_family': {f: float(np.mean([r['blind']['generations'][-1]['deployed_by_family'][f]
                                                             for r in group])) for f in FAMILIES},
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/s1/pilot')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use a new empty output directory')
    sys.path.insert(0, str(LAB))
    from experiment import back, forward, sample

    with np.load(SUPPLIED, allow_pickle=False) as archive:
        reference = archive[OPERATOR_KEY]
    reference.setflags(write=False)
    evaluator = EpisodeEvaluator(sample, forward, back, logit(reference))
    witness = FrozenWitness(reference)
    shadow, shadow_fit = fit_shadow(reference)
    write(args.output / 'manifest.json', {'seeds': SEEDS, 'generations': GENERATIONS, 'families': FAMILIES,
                                          'arms': ARMS, 'steps': STEPS, 'packet': PACKET, 'update_batch': UPDATE_BATCH,
                                          'query_count': QUERY_COUNT, 'loss_checkpoints': CHECKPOINTS, 'bank_counts': COUNTS,
                                          'retention_tolerance': witness.retention_tolerance,
                                          'improvement_floor': witness.improvement_floor,
                                          'reference_archive_sha256': fingerprint(SUPPLIED), 'reference_key': OPERATOR_KEY,
                                          'source_sha256': {p.name: fingerprint(p) for p in
                                                            [Path(__file__), LAB/'experiment.py', *sorted(
                                                                (ROOT/'src/sakshi/recursive').glob('*.py'))]},
                                          'python': sys.version, 'numpy': np.__version__, 'device': 'cpu'})
    write(args.output / 'witness.json', {'exact': audit(reference), 'learned_shadow': shadow_fit})
    start = time.perf_counter()
    all_trials = {}
    for seed in SEEDS:
        banks = {gen: {name: tasks(evaluator, seed, gen, name) for name in ('search', 'preview', 'gate', 'protected')}
                 for gen in range(1, GENERATIONS+1)}
        for arm in ARMS:
            all_trials[seed, arm] = generations(evaluator, witness, shadow, seed, arm, banks, args.output)
            print(f'frozen {seed} {arm}', flush=True)
    ledgers = [ledger for _, ledger in all_trials.values()]
    assert all(ledger == ledgers[0] for ledger in ledgers), 'adaptation budgets differ'
    runs = []
    for (seed, arm), (trials, ledger) in all_trials.items():
        blind = blind_replay(evaluator, witness, shadow, trials, seed, arm)
        write(args.output / f'{seed}_{arm}_blind.json', blind)
        gates = [{'accepted': t.row['accepted'], 'harmful': t.row['gate']['harmful'],
                  'updater_changed': t.row['updater_change_norm'] > 0} for t in trials]
        runs.append({'arm': arm, 'gate': gates, 'blind': blind})
        print(f'blind {seed} {arm} final={blind["generations"][-1]["deployed"]:.5f}', flush=True)
    report_ledgers = [r['blind']['ledger'] for r in runs]
    assert all(ledger == report_ledgers[0] for ledger in report_ledgers), 'report budgets differ'
    total = Counter()
    for ledger in (*ledgers, *report_ledgers):
        total.update(ledger)
    write(args.output / 'summary.json', {'arms': summarize(runs), 'adaptation_per_arm_seed': ledgers[0],
                                         'blind_per_arm_seed': report_ledgers[0], 'total': dict(total),
                                         'seconds': time.perf_counter()-start})


if __name__ == '__main__':
    main()
