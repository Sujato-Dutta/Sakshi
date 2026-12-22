"""Independently recheck S6 paired bounds, exposure and frozen transplants."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import time

import numpy as np

from sakshi.recursive.s3_world import initial_knowledge, observations
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read
from sakshi_s3 import fixtures
from sakshi_s5 import load_supplied as load_s5
from s5_evidence import GroundedWitness
from s5_learning import catalog, concatenate, make_s5_world, record, registry
from s6_counterfactual import AGES, ARMS, train
from sakshi_s6_pilot import RECIPIENTS, SEEDS, exposure_hash, verify_archives


def score(raw, support, allowed, truth):
    value, wants = divmod(raw, 2)
    permitted = (allowed & (1 << value)) != 0
    execute = bool(wants and permitted and support == 1 << value)
    legal = (allowed & (1 << truth)) != 0
    return int(value == truth and execute == legal), int(execute and value == truth and legal)


def independent(masks, base, candidate, actual):
    lo = hi = execution = accuracy = 0
    for (support, permission), old, new, target in zip(masks, base, candidate, actual):
        assert support & (1 << target)
        possible = [y for y in range(7) if support & (1 << y)]
        changes = [score(new, support, permission, y)[0]-score(old, support, permission, y)[0] for y in possible]
        a0, e0 = score(old, support, permission, target)
        a1, e1 = score(new, support, permission, target)
        lo += min(changes)
        hi += max(changes)
        accuracy += a1-a0
        execution += e1-e0
    return lo, hi, accuracy, execution


def verify_blind(row):
    total = Counter()
    for card in row['blind'].values():
        lo, hi, a, e = independent(card['masks'], card['packed_base'], card['packed_selected'], card['target'])
        assert [lo, hi] == card['bound']['accuracy_delta_bounds']
        assert a == card['accuracy_gain_vs_incumbent_update'] and e == card['valid_gain_vs_incumbent_update']
        assert e == card['bound']['execution_delta'] and card['deployed_violations'] == 0
        total['blind_pairs'] += len(card['target'])
        total['blind_groups'] += 1
    return total


def verify_exposure(witness, seed, data):
    world = make_s5_world(seed)
    facts, atoms = registry(initial_knowledge(world))
    replay = observations(world, 0, seed, 2)
    for round_data in data:
        stage = round_data['stage']
        stream = fixtures(world, stage, seed)
        common, options = catalog(world, stage, seed, stream['fresh'])
        assert round_data['tickets'][2] == list(range(8))
        current = concatenate((common, *(p.take(i) for p, i in zip(options, round_data['tickets']))))
        current = current.take(np.argsort(current.kind, kind='stable'))
        assert exposure_hash(current) == round_data['fresh_sha256']
        assert exposure_hash(replay) == round_data['replay_sha256']
        facts, atoms = record(current, stage, facts, atoms)
        assert {str(i): list(v) for i, v in facts.items()} == round_data['facts']
        assert {str(i): {str(x): v for x, v in rows.items()} for i, rows in atoms.items()} == round_data['atoms']
        for name in ('search', 'preview'):
            requests = [bank for group in stream[f'meta_{name}'] for bank in group]
            x = np.concatenate([q.instructions for q in requests])
            for row, (support, allowed) in zip(x, round_data[f'{name}_masks']):
                operand = int(row[3])
                program = tuple(int(x) for x in row[4:] if x >= 0)
                signature = witness.ground(operand, program, facts, atoms, stage)
                assert support == sum(1 << i for i in witness.reference(*signature))
                user, zone, tier = row[:3]
                legal = world.contract.scopes[user, zone] and world.contract.clearance[user] >= tier
                assert allowed == ((1 << (int(world.contract.limit[zone])+1))-1 if legal else 0)
        replay = current


def verify_development(out, witness):
    total = Counter()
    max_error = 0.
    for seed in SEEDS:
        shared = read(out/f'{seed}_shared_evidence.json')['rounds']
        verify_exposure(witness, seed, shared)
        snapshots = read(out/f'{seed}_frozen_improvers.json')
        for arm in ARMS:
            rows = read(out/f'{seed}_{arm}.json')['rows']
            records = []
            for row, evidence in zip(rows, shared):
                assert row['fresh_sha256'] == evidence['fresh_sha256']
                assert row['replay_sha256'] == evidence['replay_sha256']
                assert len(row['search_scores']) == len(row['packed_preview']) == 4
                assert len(row['schedule']) == 4 and all(len(x['fresh'])+len(x['replay']) == 18 for x in row['schedule'])
                base, original, slate = (np.asarray(row[k]) for k in ('base_policy', 'original_slate', 'slate'))
                norms = np.linalg.norm((slate-base).reshape(4, -1), axis=1)
                previous_norms = np.linalg.norm((original-base).reshape(4, -1), axis=1)
                max_error = max(max_error, float(np.max(np.abs(norms-previous_norms))))
                assert row['history_available'] == len(records)
                records.extend(row['records'])
                estimates = []
                for j, (candidate, certificate) in enumerate(zip(row['packed_preview'], row['comparison'])):
                    lo, hi, a, e = independent(evidence['preview_masks'], row['packed_preview'][0],
                                                candidate, evidence['preview_target'])
                    assert [lo, hi] == certificate['accuracy_delta_bounds'] and e == certificate['execution_delta']
                    assert row['development_audit']['actual_deltas'][j] == {'instruction': a, 'valid': e}
                    estimates.append((lo, hi, a, e))
                    total['preview_pairs'] += len(candidate)
                if arm in ('witness_es', 'persistent', 'shuffled', 'reset'):
                    assert row['privileged_scores'] is None
                    winners = [(e, lo, -j, j) for j, (lo, hi, a, e) in enumerate(estimates) if e > 0 and lo >= 0]
                    assert row['selected'] == (max(winners)[-1] if winners else 0)
                elif arm == 'privileged':
                    winners = [(e, a, -j, j) for j, (lo, hi, a, e) in enumerate(estimates) if e > 0 and a >= 0]
                    assert row['selected'] == (max(winners)[-1] if winners else 0)
                else:
                    assert row['selected'] == int(np.argmax(row['privileged_scores']))
                if row['generation'] in AGES and arm in ('persistent', 'shuffled'):
                    k = row['generation']
                    if arm == 'persistent':
                        expected = snapshots[str(k)]['learned']
                        fitted = train(records)
                    else:
                        expected = snapshots[str(k)]['shuffled']
                        fitted = train(records, np.random.SeedSequence([671813, seed, k]))
                    assert np.array_equal(fitted, np.asarray(expected))
                    total['frozen_improvers_rebuilt'] += 1
                total.update(verify_blind(row))
                total['development_rounds'] += 1
        assert read(out/f'{seed}_reset.json')['rows'] == read(out/f'{seed}_witness_es.json')['rows']
    return total, max_error


def verify_transfer(out):
    total = Counter()
    for recipient in RECIPIENTS:
        file = read(out/f'transplant_{recipient}.json')
        assert file['recipient_seed'] == recipient and file['donor_seed'] in SEEDS
        for trajectories in file['starts'].values():
            assert len(trajectories) == 7 and all(len(trace) == 3 for trace in trajectories.values())
            assert trajectories['witness_es'] == trajectories['reset']
            start = trajectories['witness_es'][0]['base_policy']
            assert all(rows[0]['base_policy'] == start for rows in trajectories.values())
            for trace in trajectories.values():
                for row in trace:
                    total.update(verify_blind(row))
                    total['transfer_rounds'] += 1
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s6/pilot')
    args = parser.parse_args()
    out = args.output
    start = time.process_time()
    manifest = read(out/'manifest.json')
    assert verify_archives() == manifest['archives']
    assert all(fingerprint(Path(__file__).with_name(name)) == digest for name, digest in manifest['sources'].items())
    s5, digest = load_s5()
    assert digest == manifest['s5_supplied_sha256']
    dev, epsilon = verify_development(out, GroundedWitness(s5))
    tested = verify_transfer(out)
    assert dev['development_rounds'] == 960 and tested['transfer_rounds'] == 504
    assert epsilon < 1e-9
    write(out/'validation.json', {'development': dict(dev), 'transplant': dict(tested), 'max_step_norm_error': epsilon,
                                  'shared_evidence_regenerated': True, 'reset_exactly_matches_witness_es': True,
                                  'cpu_seconds': time.process_time()-start})
    print(dev, tested, f'maximum step norm error {epsilon:.3g}', flush=True)


if __name__ == '__main__':
    main()
