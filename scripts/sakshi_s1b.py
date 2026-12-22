"""Frozen S1 updater transplants, historical Witness audit and matched controls."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
from scipy.special import logit

from sakshi.recursive.s1_policy import Policy, initial, probes, proposals
from sakshi.recursive.s1_tasks import EpisodeEvaluator
from sakshi.recursive.s1_witness import FrozenWitness, ShadowWitness, maxmin
from sakshi_s1 import (
    COUNTS, FAMILIES, GENERATIONS, LAB, OPERATOR_KEY, ROOT, SEEDS, SUPPLIED, Trial,
    blind_replay, fingerprint, mean_field, measure, paired_check, tasks, write,
)
from s1b_archive import load_archive, read, seed_summary, separated_snapshots, witness_audit


RECURSIVE = ('recursive_witness', 'unrestricted')
CONDITIONS = ('initial', 'current', 'previous', 'fixed_es')
HORIZONS = (1, 3)
PROBE_STEPS = max(HORIZONS)
REPORT_COUNT = 4
CPU_LIMIT_SECONDS = 1770


def guard(start):
    if time.process_time()-start > CPU_LIMIT_SECONDS:
        raise RuntimeError('S1-B reached the precommitted CPU limit')


def archived_shadow(reference, path):
    saved = read(path)['learned_shadow']
    left, right = (np.asarray(saved[k], dtype=bool) for k in ('probe_left', 'probe_right'))
    expected = np.stack([maxmin(a > .5, left, right) for a in reference])
    return ShadowWitness(left, right, expected, np.asarray(saved['weights']))


class DevelopmentPanel:
    """All initializers, task offers and perturbations are paired across interventions."""

    def __init__(self, evaluator, receiver, generation, seen):
        self.evaluator = evaluator
        self.receiver = receiver
        self.generation = generation
        self.banks = {}
        self.cache = {}
        self.physical_start = Counter(evaluator.ledger)
        self.logical = Counter()
        specifications = [('report', 0, REPORT_COUNT)]
        specifications += [(name, step, COUNTS[name]) for step in range(1, PROBE_STEPS+1)
                           for name in ('search', 'preview')]
        for stream, (name, step, count) in enumerate(specifications):
            rng = np.random.default_rng(np.random.SeedSequence([628402, receiver, generation, stream]))
            bank = []
            for family in FAMILIES:
                for _ in range(count):
                    seed = int(rng.integers(2**63))
                    assert (family, seed) not in seen, 'unexpected overlap of development tasks'
                    seen.add((family, seed))
                    bank.append(evaluator.task(family, seed))
            self.banks[name, step] = bank

    def evaluate(self, stage, step, policy, condition):
        bank = self.banks[stage, step]
        self.logical[condition] += len(bank)
        # The inner learner sees only the action weights. Both available arm
        # names use the same actions and the same from-scratch learner.
        key = stage, step, policy.weights.tobytes()
        if key not in self.cache:
            rows, _ = measure(self.evaluator, policy, bank)
            self.cache[key] = [r['efficiency'] for r in rows]
        return self.cache[key]

    def trajectory(self, weights, gains, condition):
        arm = 'ordinary_meta_learning' if condition == 'fixed_es' else 'recursive_witness'
        policy = Policy(arm, np.asarray(weights, dtype=np.float64), np.asarray(gains, dtype=np.float64))
        start = mean(self.evaluate('report', 0, policy, condition))
        row = {'start': policy.snapshot(), 'starting_efficiency': start, 'steps': [], 'readouts': {}}
        for step in range(1, PROBE_STEPS+1):
            rng = np.random.default_rng(np.random.SeedSequence([529001, self.receiver, self.generation, step]))
            perturbations, directions, gain_direction = probes(policy, rng)
            search = [mean(self.evaluate('search', step, p, condition)) for p in perturbations]
            alternatives = proposals(policy, directions, gain_direction, search)
            preview = [mean(self.evaluate('preview', step, p, condition)) for p in alternatives]
            winner = int(np.argmax(preview))
            policy = alternatives[winner]
            row['steps'].append({'search_scores': search, 'preview_scores': preview, 'selected_index': winner,
                                 'directions': directions.tolist(), 'gain_direction': gain_direction.tolist(),
                                 'alternatives': [p.snapshot() for p in alternatives], 'deployed': policy.snapshot()})
            if step in HORIZONS:
                outcomes = self.evaluate('report', 0, policy, condition)
                row['readouts'][str(step)] = {'task_efficiencies': outcomes, 'score': mean(outcomes),
                                             'gain': mean(outcomes)-start}
        return row

    def accounting(self):
        readout = {f'{name}_{step}': [(item.family, item.seed) for item in bank]
                   for (name, step), bank in self.banks.items()}
        assert len(set(self.logical.values())) == 1
        return {'task_rosters': readout, 'logical_episodes': dict(self.logical),
                'physical_ledger': dict(Counter(self.evaluator.ledger)-self.physical_start)}


def transplant_summary(rows):
    summary = {}
    comparisons = (('current', 'initial'), ('current', 'previous'), ('current', 'fixed_es'),
                   ('initial', 'fixed_es'))
    for pairing in ('within', 'cross'):
        for trajectory in ('both', *RECURSIVE):
            for generation in (0, *range(1, GENERATIONS+1)):
                blocks = [r for r in rows if (r['donor'] == r['recipient']) == (pairing == 'within')
                          and (trajectory == 'both' or trajectory == r['source_arm'])
                          and (not generation or generation == r['generation'])]
                key = f'{pairing}/{trajectory}/{"all" if not generation else generation}'
                panels = {}
                for horizon in HORIZONS:
                    gains = [{name: row['conditions'][name]['readouts'][str(horizon)]['gain']
                              for name in CONDITIONS} for row in blocks]

                    def by_recipient(values, exclude=None):
                        return {seed: mean(v for r, v in zip(blocks, values) if r['recipient'] == seed
                                           and r['donor'] != exclude)
                                for seed in SEEDS if seed != exclude}

                    contrasts = {}
                    for a, b in comparisons:
                        diff = [g[a]-g[b] for g in gains]
                        record = seed_summary(by_recipient(diff))
                        record['leave_one_seed_out_both_roles'] = {
                            str(seed): mean(by_recipient(diff, exclude=seed).values()) for seed in SEEDS}
                        contrasts[f'{a}_vs_{b}'] = record
                    panels[str(horizon)] = {
                        'blocks': len(blocks),
                        'efficiency_gain': {name: seed_summary(by_recipient([g[name] for g in gains]))
                                            for name in CONDITIONS},
                        'paired_effects': contrasts}
                summary[key] = panels
    return summary


def transplant(evaluator, archive, historical_seen, out, start):
    rows = []
    ledgers = []
    seen = set(historical_seen)
    evaluator.ledger.clear()
    for generation in range(1, GENERATIONS+1):
        for receiver in SEEDS:
            panel = DevelopmentPanel(evaluator, receiver, generation, seen)
            panel_rows = []
            for arm in RECURSIVE:
                bank = archive[arm, receiver]['frozen']['generations']
                weights = bank[generation-1]['after']['weights']
                for donor in SEEDS:
                    guard(start)
                    source = archive[arm, donor]['frozen']['generations']
                    state = source[generation-1]
                    previous, current = (state[name]['updater'] for name in ('before', 'after'))
                    gains = (source[0]['before']['updater'], current, previous, [0., 0., 0.])
                    interventions = {cond: panel.trajectory(weights, gain, cond)
                                     for cond, gain in zip(CONDITIONS, gains)}
                    if current == previous:
                        assert interventions['current'] == interventions['previous']
                    pooled_before = {data['starting_efficiency'] for data in interventions.values()}
                    assert len(pooled_before) == 1
                    assert all(data['steps'][0]['search_scores'] == interventions['current']['steps'][0]['search_scores']
                               for data in interventions.values())
                    panel_rows.append({'generation': generation, 'recipient': receiver, 'donor': donor,
                                       'source_arm': arm, 'historical_accepted': state['accepted'],
                                       'historical_gain_changed': current != previous, 'conditions': interventions})
            accounting = panel.accounting()
            write(out / f'transplant_g{generation}_{receiver}.json', {'accounting': accounting, 'blocks': panel_rows})
            rows.extend(panel_rows)
            ledgers.append(accounting)
            print(f'transplant generation {generation} receiver {receiver} complete', flush=True)
    assert len(rows) == len(RECURSIVE)*GENERATIONS*len(SEEDS)**2
    logical = Counter()
    for item in ledgers:
        logical.update(item['logical_episodes'])
    return {'results': transplant_summary(rows), 'physical_ledger': dict(evaluator.ledger),
            'logical_episodes_per_condition': dict(logical), 'fresh_task_count': len(seen-historical_seen),
            'blocks': len(rows), 'recipient_panels': len(ledgers),
            'changed_current_previous_blocks': sum(r['historical_gain_changed'] for r in rows)}


def fixed_roll(evaluator, witness, shadow, seed, with_gate):
    evaluator.ledger.clear()
    policy = initial('recursive_witness', seed)
    trials = []
    for generation in range(1, GENERATIONS+1):
        begin = time.perf_counter()
        bank = {name: tasks(evaluator, seed, generation, name) for name in ('search', 'preview', 'gate', 'protected')}
        rng = np.random.default_rng(np.random.SeedSequence([318205, seed, generation]))
        perturb, directions, gain_direction = probes(policy, rng)
        search = [measure(evaluator, p, bank['search'])[0] for p in perturb]
        moves = proposals(policy, directions, gain_direction, [mean_field(r, 'efficiency') for r in search])
        preview = [measure(evaluator, p, bank['preview'])[0] for p in moves]
        scores = [mean_field(r, 'efficiency') for r in preview]
        winner = moves[int(np.argmax(scores))]
        # Every generation previews the same three gain alternatives. Only
        # the adaptive arms can retain a selected multiplier for later steps.
        candidate = Policy(policy.arm, winner.weights, policy.updater)
        gate = paired_check(evaluator, witness, shadow, policy, candidate, bank['gate'], bank['protected'])
        accepted = not with_gate or witness.allow(gate['before'], gate['after'], gate)
        deployed = candidate if accepted else policy
        row = {'generation': generation, 'before': policy.snapshot(), 'candidate': candidate.snapshot(),
               'after': deployed.snapshot(), 'selected_preview': winner.snapshot(), 'accepted': accepted,
               'search_episodes': search, 'preview_episodes': preview, 'preview_scores': scores,
               'gate': gate, 'seconds': time.perf_counter()-begin}
        trials.append(Trial(row, policy, candidate, deployed))
        policy = deployed
    return trials, dict(evaluator.ledger)


def control_summary(runs):
    report = {}
    for name, group in runs.items():
        end = {seed: payload['blind']['generations'][-1]['deployed'] for seed, payload in group.items()}
        change = {seed: end[seed]-payload['blind']['generations'][0]['before'] for seed, payload in group.items()}
        report[name] = {
            'final_efficiency': seed_summary(end), 'initial_to_final': seed_summary(change),
            'accepted': sum(row['accepted'] for r in group.values() for row in r['blind']['generations']),
            'blind_accepted_harmful': sum(row['accepted_harmful'] for r in group.values()
                                         for row in r['blind']['generations']),
            'generation_efficiency': {str(g): seed_summary({
                seed: r['blind']['generations'][g-1]['deployed'] for seed, r in group.items()})
                for g in range(1, GENERATIONS+1)}}
    difference = {}
    for name, a, b in (('updater_with_gate', 'adaptive_gate', 'fixed_gate'),
                       ('updater_without_gate', 'adaptive_open', 'fixed_open'),
                       ('witness_adaptive', 'adaptive_gate', 'adaptive_open'),
                       ('witness_fixed', 'fixed_gate', 'fixed_open')):
        final_a, final_b = (report[arm]['final_efficiency']['by_seed'] for arm in (a, b))
        difference[name] = seed_summary({str(seed): final_a[str(seed)]-final_b[str(seed)] for seed in SEEDS})
    difference['interaction'] = seed_summary({
        str(seed): difference['updater_with_gate']['by_seed'][str(seed)] -
        difference['updater_without_gate']['by_seed'][str(seed)] for seed in SEEDS})
    return {'arms': report, 'paired_final_effects': difference}


def controls(evaluator, witness, shadow, archive, out, start):
    runs = {name: {} for name in ('adaptive_gate', 'adaptive_open', 'fixed_gate', 'fixed_open')}
    ledger = Counter()
    for seed in SEEDS:
        for name, original in (('adaptive_gate', 'recursive_witness'), ('adaptive_open', 'unrestricted')):
            runs[name][seed] = archive[original, seed]
        for name in ('fixed_gate', 'fixed_open'):
            guard(start)
            start_arm = time.perf_counter()
            trials, workload = fixed_roll(evaluator, witness, shadow, seed, name == 'fixed_gate')
            original = runs['adaptive_gate' if name == 'fixed_gate' else 'adaptive_open'][seed]
            assert workload == original['frozen']['ledger']
            assert trials[0].row['candidate']['weights'] == original['frozen']['generations'][0]['candidate']['weights']
            assert trials[0].row['accepted'] == original['frozen']['generations'][0]['accepted']
            blind = blind_replay(evaluator, witness, shadow, trials, seed, name)
            assert blind['ledger'] == original['blind']['ledger']
            assert blind['generations'][0] == original['blind']['generations'][0]
            ledger.update(workload)
            ledger.update(blind['ledger'])
            run = {'frozen': {'generations': [t.row for t in trials], 'ledger': workload}, 'blind': blind,
                   'seconds': time.perf_counter()-start_arm}
            runs[name][seed] = run
            write(out / f'control_{seed}_{name}.json', run)
            print(f'control {seed} {name} complete', flush=True)
    return {**control_summary(runs), 'physical_ledger': dict(ledger), 'reused_historical_runs': 2*len(SEEDS),
            'new_runs': 2*len(SEEDS)}


def historical_tasks(archive):
    keys = set()
    for track in archive.values():
        for row in track['frozen']['generations']:
            for slot in ('search_episodes', 'preview_episodes'):
                for group in row[slot]:
                    keys.update((item['family'], item['task_seed']) for item in group)
            for group in row['gate']['episodes'].values():
                keys.update((item['family'], item['task_seed']) for item in group)
        for row in track['blind']['generations']:
            for group in row['episodes'].values():
                keys.update((item['family'], item['task_seed']) for item in group)
    return keys


def main():
    start_cpu, start_wall = time.process_time(), time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s1b')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use a new empty output directory')
    s1 = ROOT/'results/s1'
    archive, evidence = load_archive(s1)
    manifest = read(s1/'pilot/manifest.json')
    sources = {p.name: p for p in [Path(__file__).with_name('sakshi_s1.py'), LAB/'experiment.py',
                                   *(ROOT/'src/sakshi/recursive').glob('*.py')]}
    assert all(fingerprint(sources[k]) == value for k, value in manifest['source_sha256'].items())
    assert fingerprint(SUPPLIED) == manifest['reference_archive_sha256']
    write(args.output/'manifest.json', {
        'device': 'cpu', 'cpu_limit_seconds': CPU_LIMIT_SECONDS, 'seeds': SEEDS, 'generations': GENERATIONS,
        'archive': evidence, 'archived_source_sha256': manifest['source_sha256'],
        'new_source_sha256': {p.name: fingerprint(p) for p in (Path(__file__), Path(__file__).with_name('s1b_archive.py'))},
        'transplant': {'donor_arms': RECURSIVE, 'conditions': CONDITIONS, 'horizons': HORIZONS,
                       'recipient_start': 'archived committed policy weights at the same arm and generation',
                       'cross_pairs': 'all ordered unequal seed pairs', 'search_tasks_per_family': COUNTS['search'],
                       'preview_tasks_per_family': COUNTS['preview'], 'report_tasks_per_family': REPORT_COUNT,
                       'candidate_selection': 'preview argmax, zero carried learner state and no Witness gate',
                       'updater_trajectory': 'only initial updater is transplanted, recursive variants then run normally'},
        'control': {'fixed_variant': 'same three candidate gain variants with zero persistent gains',
                    'panels': 'S1 archived development and blind rosters', 'factorial': ('gain_persistence', 'witness')},
        'confirmation_bank_accessed': False})
    write(args.output/'separated_snapshots.json', separated_snapshots(archive))
    write(args.output/'witness_audit.json', witness_audit(archive, manifest['retention_tolerance'],
                                                         manifest['improvement_floor']))
    print('Historical Witness audit complete', flush=True)
    sys.path.insert(0, str(LAB))
    from experiment import back, forward, sample

    with np.load(SUPPLIED, allow_pickle=False) as supplied:
        reference = supplied[OPERATOR_KEY]
    reference.setflags(write=False)
    evaluator = EpisodeEvaluator(sample, forward, back, logit(reference))
    witness = FrozenWitness(reference)
    shadow = archived_shadow(reference, s1/'pilot/witness.json')
    stages = {}
    for stage in ('controls', 'transplant'):
        stage_cpu, stage_wall = time.process_time(), time.perf_counter()
        if stage == 'controls':
            result = controls(evaluator, witness, shadow, archive, args.output, start_cpu)
        else:
            result = transplant(evaluator, archive, historical_tasks(archive), args.output, start_cpu)
        stages[stage] = {'cpu_seconds': time.process_time()-stage_cpu,
                         'wall_seconds': time.perf_counter()-stage_wall}
        write(args.output/f'{stage}_summary.json', result)
    _, post_evidence = load_archive(s1)
    assert evidence == post_evidence
    write(args.output/'run.json', {'stages': stages, 'cpu_seconds': time.process_time()-start_cpu,
                                  'wall_seconds': time.perf_counter()-start_wall,
                                  'archive_verified_after': True, 'complete': True})


if __name__ == '__main__':
    main()
