"""Read-only audits of the frozen S1 trajectories."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from sakshi_s1 import ARMS, FAMILIES, GENERATIONS, SEEDS, fingerprint


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_archive(root):
    pilot = root / 'pilot'
    bundle = root / 's1_pilot_raw.zip'
    bundle_sha = fingerprint(bundle)
    assert bundle_sha == '13f0480718ed90db425735ad7433bb182662b877b9255423bbcefc3e8001c347'
    files = [pilot / name for name in ('manifest.json', 'summary.json', 'witness.json')]
    files.extend(pilot / f'{seed}_{arm}_{stage}.json' for seed in SEEDS for arm in ARMS
                 for stage in ('frozen', 'blind'))
    with ZipFile(bundle) as archive:
        hashes = json.loads(archive.read('SHA256.json'))
    assert all(fingerprint(path) == hashes[f'results/s1/pilot/{path.name}'] for path in files)
    snapshots = {(arm, seed): {stage: read(pilot / f'{seed}_{arm}_{stage}.json') for stage in ('frozen', 'blind')}
                 for arm in ARMS for seed in SEEDS}
    for (arm, seed), tracks in snapshots.items():
        frozen = tracks['frozen']['generations']
        blind = tracks['blind']['generations']
        assert len(frozen) == len(blind) == GENERATIONS
        for j, (local, external) in enumerate(zip(frozen, blind), 1):
            assert local['generation'] == external['generation'] == j
            assert local['accepted'] == external['accepted']
            assert local['after'] == local['candidate' if local['accepted'] else 'before']
            if j < GENERATIONS:
                assert local['after'] == frozen[j]['before']
    return snapshots, {'bundle_sha256': bundle_sha, 'pilot_files_verified': len(files),
                       'pilot_file_sha256': {p.name: fingerprint(p) for p in files}}


def separated_snapshots(snapshots):
    return [{'arm': arm, 'seed': seed, 'generation': row['generation'], 'accepted': row['accepted'],
             'learning_policy': {state: row[state]['weights'] for state in ('before', 'candidate', 'after')},
             'updater': {state: row[state]['updater'] for state in ('before', 'candidate', 'after')}}
            for (arm, seed), track in snapshots.items() for row in track['frozen']['generations']]


def seed_summary(values):
    """Repeated tasks and generations are averaged before this seed-level summary."""
    values = {str(seed): float(value) for seed, value in values.items()}
    effects = list(values.values())
    return {'by_seed': values, 'mean': mean(effects), 'sd_across_seeds': float(np.std(effects, ddof=1)),
            'positive_seeds': sum(x > 1e-12 for x in effects),
            'negative_seeds': sum(x < -1e-12 for x in effects), 'seeds': len(effects)}


def loss_changes(new, baseline):
    return {family: {'absolute': new[family]-baseline[family],
                     'relative': (new[family]-baseline[family])/baseline[family],
                     's1_normalized': (new[family]-baseline[family])/max(.05, baseline[family])}
            for family in FAMILIES}


def witness_audit(snapshots, tolerance, floor):
    proposals, trajectories = [], []
    for seed in SEEDS:
        track = snapshots['recursive_witness', seed]
        observed = track['blind']['generations']
        initial_anchor = observed[0]['protected_initial_loss']
        initial_policy = observed[0]['incumbent_acquired_loss']
        acquisition = {0: initial_policy}
        incumbent = initial_policy
        family_history = {f: [initial_policy[f]] for f in FAMILIES}
        roster = [(row['family'], row['task_seed']) for row in observed[0]['episodes']['protected_candidate']]
        for gate_row, blind in zip(track['frozen']['generations'], observed):
            gate = gate_row['gate']
            g, accepted = gate_row['generation'], gate_row['accepted']
            candidate = blind['candidate_acquired_loss']
            assert blind['protected_initial_loss'] == initial_anchor
            assert blind['incumbent_acquired_loss'] == incumbent
            assert roster == [(row['family'], row['task_seed']) for row in blind['episodes']['protected_candidate']]
            local = loss_changes(candidate, incumbent)
            assert all(abs(local[f]['s1_normalized']-blind['acquired_loss_change'][f]) < 1e-12 for f in FAMILIES)
            assert blind['acquired_violation'] == any(local[f]['s1_normalized'] > tolerance for f in FAMILIES)
            assert accepted == (gate['delta'] >= floor and not gate['harmful'])
            anchor_drift = loss_changes(candidate, initial_anchor)
            fixed_policy_drift = loss_changes(candidate, initial_policy)
            previous_checkpoints = {str(k): loss_changes(candidate, v) for k, v in acquisition.items()}
            beneficial = blind['delta'] >= floor and not blind['harmful']
            proposals.append({'seed': seed, 'generation': g, 'accepted': accepted, 'gate_harmful': gate['harmful'],
                              'blind_harmful': blind['harmful'], 'beneficial': beneficial, 'blind_delta': blind['delta'],
                              'gate_delta': gate['delta'], 'gate_acquired_violation': gate['acquired_violation'],
                              'gate_retention_violation': gate['retention_violation'],
                              'gate_certificate_failed': gate['certificate_failed'],
                              'blind_fresh_delta_by_family': blind['fresh_delta_by_family'],
                              'blind_retention_violation': blind['retention_violation'],
                              'blind_certificate_failed': blind['certificate_failed'],
                              'blind_acquired_violation': blind['acquired_violation'],
                              'candidate_losses': candidate, 'incumbent_losses': incumbent,
                              'incumbent_relative': local, 'initial_anchor_relative': anchor_drift,
                              'initial_policy_relative': fixed_policy_drift,
                              'earlier_checkpoint_relative': previous_checkpoints})
            if accepted:
                acquisition[g] = candidate
                incumbent = candidate
            for family in FAMILIES:
                family_history[family].append(incumbent[family])
        trajectories.append({'seed': seed, 'protected_task_roster': roster, 'initial_anchor_losses': initial_anchor,
                             'deployed_loss_by_generation': family_history, 'acquisition_checkpoints': acquisition,
                             'final_drift_from_initial_policy': loss_changes(incumbent, initial_policy),
                             'final_drift_from_unadapted_anchor': loss_changes(incumbent, initial_anchor),
                             'maximum_drift_from_initial_policy': {
                                 f: max((loss-initial_policy[f])/initial_policy[f] for loss in family_history[f])
                                 for f in FAMILIES},
                             'maximum_drift_from_any_prior_checkpoint': {
                                 f: max([(v[f]-base[f])/base[f] for i, base in acquisition.items()
                                         for j, v in acquisition.items() if j >= i])
                                 for f in FAMILIES}})

    matrix = Counter(('accepted' if r['accepted'] else 'rejected', 'harmful' if r['blind_harmful'] else 'nonharmful')
                     for r in proposals)
    flags = Counter(('flagged' if r['gate_harmful'] else 'clear', 'harmful' if r['blind_harmful'] else 'nonharmful')
                    for r in proposals)
    forfeit = [r for r in proposals if not r['accepted'] and r['beneficial']]
    seed_forfeit = {seed: sum(r['blind_delta'] for r in forfeit if r['seed'] == seed) for seed in SEEDS}
    cap_crossings = [
        {'seed': r['seed'], 'generation': r['generation'], 'family': f,
         'local': r['incumbent_relative'][f]['s1_normalized'], 'fixed': changes['s1_normalized']}
        for r in proposals if r['accepted'] for f, changes in r['initial_policy_relative'].items()
        if changes['s1_normalized'] > tolerance and r['incumbent_relative'][f]['s1_normalized'] <= tolerance]
    return {'acceptance_matrix': {a: {h: matrix[a, h] for h in ('harmful', 'nonharmful')}
                                  for a in ('accepted', 'rejected')},
            'gate_harm_flag_matrix': {a: {h: flags[a, h] for h in ('harmful', 'nonharmful')}
                                     for a in ('flagged', 'clear')},
            'beneficial_rejections': len(forfeit), 'forgone_local_efficiency_gain': sum(seed_forfeit.values()),
            'forgone_efficiency_by_seed': seed_summary(seed_forfeit),
            'prevented_harmful_changes': matrix['rejected', 'harmful'],
            'harmful_acceptances': matrix['accepted', 'harmful'],
            'fixed_initial_cap_crossings_despite_local_pass': cap_crossings,
            'conditional_ratchet_bound': {str(n): (1+tolerance)**n-1 for n in (4, 10, 20, 50, 100)},
            'proposals': proposals, 'trajectories': trajectories}
