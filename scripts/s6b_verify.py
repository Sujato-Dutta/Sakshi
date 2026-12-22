"""Validate frozen references, paired signs, slate norms and held-out outcomes."""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from sakshi.recursive.s3_learning import BASE_WEIGHTS
from sakshi.recursive.s3_world import initial_knowledge, observations
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read
from sakshi_s3 import fixtures
from sakshi_s5 import load_supplied as load_s5
from sakshi_s6_pilot import candidate_packet as original_packet, load_s6, shared_packet
from s5_evidence import GroundedWitness
from s5_learning import make_s5_world, registry
from s6_counterfactual import AGES, generate, train
from s6_verify import independent, score, verify_blind
from sakshi_s6b import RECIPIENTS, SEEDS, candidate_packet, frozen_archive, import_probe
from s6b_search import ARMS, candidates


def zero_crosscheck(probe, promotion, witness):
    seed = SEEDS[0]
    world = make_s5_world(seed)
    reference = initial_knowledge(world)
    facts, atoms = registry(reference)
    memory = observations(world, 0, seed, 2)
    packet = shared_packet(witness, world, reference, memory, facts, atoms, fixtures(world, 1, seed), seed, 1)
    for original, current in (('neutral_fixed_es', 'neutral_fixed_es'), ('witness_es', 'execution_witness_es')):
        _, state0, _, old = generate(promotion, world, reference, reference, BASE_WEIGHTS,
                                     original_packet(packet, original), None, original, seed, 1)
        _, state1, _, new = candidates(probe, promotion, world, reference, reference, BASE_WEIGHTS,
                                      candidate_packet(packet, current), None, current, seed, 1)
        assert np.array_equal(state0, state1)
        assert old['slate'] == new['slate'] and old['selected'] == new['selected']
        assert old['search_predictions'] == new['search_predictions'] and old['packed_preview'] == new['packed_preview']
        assert old['comparison'] == new['comparison']
    return 2


def actual_utility_delta(panel, old, new, target):
    base, candidate, e0, e1, legal = 0, 0, 0, 0, 0
    for (s, a), minus, plus, y in zip(panel, old, new, target):
        assert s & (1 << y)
        c0, u0 = score(minus, s, a, y)
        c1, u1 = score(plus, s, a, y)
        base += c0
        candidate += c1
        e0 += u0
        e1 += u1
        legal += bool(a & (1 << y))
    return .5*((candidate-base)/len(panel)+(e1-e0)/max(1, legal)), e1-e0


def norm_error(row):
    slate, original, base = (np.asarray(row[k]) for k in ('slate', 'original_slate', 'base_policy'))
    differences = np.linalg.norm((slate-base).reshape(4, -1), axis=1)-np.linalg.norm((original-base).reshape(4, -1), axis=1)
    assert np.all(np.abs(slate) <= 1.5+1e-12)
    assert np.array_equal(slate[:3], original[:3])
    return float(np.max(np.abs(differences)))


def development(out):
    checks = Counter()
    max_norm = 0.
    per_arm = {}
    for seed in SEEDS:
        evidence = read(out/f'{seed}_evidence.json')['rounds']
        frozen = read(out/f'{seed}_improvers.json')
        for arm in ARMS:
            rows = read(out/f'{seed}_{arm}.json')['rows']
            history = []
            arm_checks = per_arm.setdefault(arm, Counter())
            for row, observed in zip(rows, evidence):
                stage = row['generation']
                assert row['fresh_sha256'] == observed['fresh_sha256'] and row['replay_sha256'] == observed['replay_sha256']
                assert len(row['schedule']) == 4 and all(len(r['fresh'])+len(r['replay']) == 18 for r in row['schedule'])
                max_norm = max(max_norm, norm_error(row))
                for pair, i in zip(row['probe_audit'], (0, 2)):
                    raw = row['search_predictions']
                    a, e = actual_utility_delta(observed['search_masks'], raw[i+1], raw[i], observed['search_targets'])
                    assert abs(a-pair['true_utility_delta']) < 1e-12 and e == pair['execution_only_delta']
                    assert pair['lower']-1e-12 <= a <= pair['upper']+1e-12
                    assert abs(pair['credit']) <= abs(a)+1e-12 and pair['credit']*a >= -1e-12
                    if arm == 'privileged_utility_es':
                        assert abs(pair['applied_feedback']-a) < 1e-12
                    elif arm == 'execution_witness_es':
                        assert abs(pair['applied_feedback']-e/len(raw[i])) < 1e-12
                    elif arm in ('certified_utility_es', 'persistent_certified_es'):
                        assert abs(pair['applied_feedback']-pair['credit']) < 1e-12
                    if abs(pair['applied_feedback']) > 1e-12:
                        arm_checks['informative'] += 1
                        arm_checks['correct'] += abs(a) > 1e-12 and a*pair['applied_feedback'] > 0
                        arm_checks['opposite'] += abs(a) > 1e-12 and a*pair['applied_feedback'] < 0
                        arm_checks['tie'] += abs(a) <= 1e-12
                    checks['paired_probe_intervals'] += 1
                winners = []
                for i, raw in enumerate(row['packed_preview']):
                    lo, hi, a, e = independent(observed['preview_masks'], row['packed_preview'][0], raw,
                                                observed['preview_targets'])
                    cert = row['comparison'][i]
                    assert [lo, hi] == cert['accuracy_delta_bounds'] and e == cert['execution_delta']
                    assert row['development_audit']['actual_deltas'][i] == {'instruction': a, 'valid': e}
                    if e > 0 and lo >= 0:
                        winners.append((e, lo, -i, i))
                    checks['promotion_request_comparisons'] += len(raw)
                if arm != 'neutral_fixed_es':
                    assert row['selected'] == (max(winners)[-1] if winners else 0)
                    assert row['neutral_preview'] is None
                else:
                    assert row['selected'] == int(np.argmax(row['neutral_preview']))
                if arm == 'persistent_certified_es':
                    assert row['history_available'] == len(history)
                    history.extend(row['records'])
                    if stage in AGES:
                        assert np.array_equal(train(history), np.asarray(frozen[str(stage)]['learned']))
                        shuffled = train(history, np.random.SeedSequence([67031, seed, stage]))
                        assert np.array_equal(shuffled, np.asarray(frozen[str(stage)]['shuffled']))
                        checks['improvers_reconstructed'] += 2
                checks.update(verify_blind(row))
                checks['development_rounds'] += 1
    return checks, per_arm, max_norm


def transfer(out):
    seen = Counter()
    for seed in RECIPIENTS:
        payload = read(out/f'transplant_{seed}.json')
        assert payload['recipient_seed'] == seed and payload['donor_seed'] in SEEDS
        assert len(payload['starts']) == 3
        for treatments in payload['starts'].values():
            start = treatments['reset'][0]['base_policy']
            assert len(treatments) == 8
            for runs in treatments.values():
                assert len(runs) == 3 and runs[0]['base_policy'] == start
                for row, reset in zip(runs, treatments['reset']):
                    assert row['fresh_sha256'] == reset['fresh_sha256'] and row['replay_sha256'] == reset['replay_sha256']
                    assert norm_error(row) < 1e-9
                    seen.update(verify_blind(row))
                    seen['transfer_steps'] += 1
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s6b/pilot')
    args = parser.parse_args()
    out = args.output
    begin = time.process_time()
    manifest = read(out/'manifest.json')
    assert frozen_archive() == manifest['archives']
    assert all(fingerprint(Path(__file__).with_name(k)) == v for k, v in manifest['source_sha256'].items())
    probe, digest = import_probe()
    promotion, parent = load_s6()
    verifier, ancestor = load_s5()
    assert (digest, parent, ancestor) == tuple(manifest[k] for k in ('probe_sha256', 'promotion_sha256', 'verifier_sha256'))
    original = zero_crosscheck(probe, promotion, GroundedWitness(verifier))
    dev, signs, max_error = development(out)
    transplants = transfer(out)
    assert dev['development_rounds'] == 800 and dev['paired_probe_intervals'] == 1600
    assert transplants['transfer_steps'] == 576 and max_error < 1e-9
    write(out/'validation.json', {'development': dev, 'transplant': transplants, 'applied_sign_check': signs,
                                  'archived_search_controls_reproduced': original, 'max_norm_error': max_error,
                                  'cpu_seconds': time.process_time()-begin})
    print(dev, transplants, 'Max norm error', max_error, flush=True)


if __name__ == '__main__':
    main()
