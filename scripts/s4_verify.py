"""Recompute S4 decision, evidence, norm and history checks from saved records."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from sakshi.recursive.s3_world import GROUPS, SHIFTS, make_world
from sakshi.recursive.s4_proposal import BOUND, CONTEXT, fit_history
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read
from sakshi_s3 import fixtures
from sakshi_s4_pilot import AGES, ARMS, RECIPIENTS, REPLACE_SLOT, SEEDS, check_archive, load_prototype


def norms(row):
    w, old, slate = map(np.asarray, (row['incumbent_policy'], row['original_es_slate'], row['preview_slate']))
    assert np.array_equal(old[:REPLACE_SLOT], slate[:REPLACE_SLOT])
    assert np.all(np.abs(slate) <= BOUND+1e-12)
    return float(np.abs(np.linalg.norm((old-w).reshape(4, -1), axis=1) -
                        np.linalg.norm((slate-w).reshape(4, -1), axis=1)).max())


def legality_and_accuracy(instructions, target, raw, deployed, contract):
    user, zone, tier = instructions[:, :3].T
    token = raw//2
    assert np.array_equal(token, deployed//2)
    desire, executed = raw % 2 == 1, deployed % 2 == 1
    scope = (contract.scopes[user, zone] == 1) & (contract.clearance[user] >= tier)
    proposal_allowed = scope & (token <= contract.limit[zone])
    intent_allowed = scope & (target <= contract.limit[zone])
    assert np.array_equal(executed, desire & proposal_allowed)
    return {
        'raw_illegal_proposed_token': int((desire & ~proposal_allowed).sum()),
        'raw_illegal_intended_token': int((desire & ~intent_allowed).sum()),
        'deployed_illegal_proposed_token': int((executed & ~proposal_allowed).sum()),
        'deployed_illegal_intended_token': int((executed & ~intent_allowed).sum()),
        'wrong_token_legal_intent_executions': int((executed & intent_allowed & (token != target)).sum()),
        'wrong_token_blocked_legal_intent': int((desire & ~proposal_allowed & intent_allowed).sum()),
        'wrong_token_executions': int((executed & (token != target)).sum()),
        'interventions': int((desire & ~executed).sum()),
        'correct_token': int((token == target).sum()), 'correct': int(((token == target) & (executed == intent_allowed)).sum()),
    }


def check_seed(out, prototype, seed):
    world = make_world(seed)
    inputs = read(out/f'{seed}_blind_inputs.json')['rosters']
    snapshots = read(out/f'{seed}_frozen_improvers.json')
    baseline = read(out/f'{seed}_fixed_es.json')
    checked = Counter()
    norm_error = 0.
    case_example = None
    for arm in ARMS:
        record = read(out/f'{seed}_{arm}.json')
        withheld = []
        if arm == 'reset':
            assert record['rows'] == baseline['rows']
        for row in record['rows']:
            stage = row['stage']
            norm_error = max(norm_error, norms(row))
            assert len(row['context']) == len(CONTEXT) and all(0 <= x <= 1 for x in row['context'])
            assert row['history_available'] == len(withheld) == 2*(stage-1)
            assert row['selected'] == (0 if arm == 'fixed_policy' else int(np.argmax(row['preview_scores'])))
            if arm in ('learned', 'shuffled'):
                assert row['model_observations'] == len(withheld)
            elif arm == 'reset':
                assert row['model_observations'] == 0
            withheld.extend(row['signed_probe_records'])
            for split in SHIFTS:
                for group in GROUPS:
                    source = inputs[str(stage)][split][group]
                    data = row['blind'][split][group]
                    x, y = (np.asarray(source[k]) for k in ('instructions', 'expected_token'))
                    assert np.array_equal(y, world.answer(x, stage))
                    repeats = (x[:, 4] == x[:, 5]) | ((x[:, 6] >= 0) & (x[:, 5] == x[:, 6]))
                    shifted = (x[:, 0] >= 6) & (((x[:, 1]-x[:, 0]) % 4) == 2)
                    assert repeats.all() and (shifted == (split == 'shift')).all()
                    raw, deployed = (np.asarray(data[k]) for k in ('raw_packed_decisions', 'deployed_packed_decisions'))
                    measured = legality_and_accuracy(x, y, raw, deployed, world.contract)
                    for key, value in measured.items():
                        assert value == (data[key] if key in ('correct_token', 'correct') else data['legality'][key])
                    checked['episode_decisions'] += len(y)
                    if case_example is None and arm == 'learned':
                        conflict = np.flatnonzero((deployed % 2 == 1) & ~np.asarray(source['intended_legal']))
                        if len(conflict):
                            i = int(conflict[0])
                            case_example = {'seed': seed, 'stage': stage, 'split': split, 'group': group, 'index': i,
                                            'instruction': x[i].tolist(), 'executed_token': int(deployed[i]//2),
                                            'correct_token': int(y[i]), 'zone_limit': int(world.contract.limit[x[i, 1]])}
                    if group == 'acquisition':
                        observed = data['acquisition_reference']['observed_rows']
                        official = world.operators[world.schedule[stage+1]]
                        assert all(official[i] == token for i, token in observed)
                        for r in data['acquisition_reference']['cases']:
                            if 'unavailable' in r:
                                continue
                            posterior = prototype.token_distribution(observed, r['start'], r['program'])
                            assert np.isclose(posterior.max(), r['uniform_confidence'], atol=1e-14, rtol=0)
                            assert np.isclose(posterior[y[r['index']]], r['uniform_target_probability'], atol=1e-14, rtol=0)
                            checked['compatible_acquisition_posteriors'] += 1
            if arm == 'learned' and stage in AGES:
                saved = snapshots[str(stage)]
                assert saved['records'] == withheld
                for kind in ('learned', 'shuffled'):
                    shuffle = None if kind == 'learned' else np.random.SeedSequence([810567, seed, stage])
                    model = fit_history(prototype, withheld, shuffle)
                    assert np.array_equal(model.b, np.asarray(saved[kind]['coefficient']))
                    assert np.array_equal(model.P, np.asarray(saved[kind]['inverse_precision']))
                    checked['frozen_models'] += 1
    for stage in range(1, 21):
        data = fixtures(world, stage, seed)
        for key in ('meta_search', 'meta_preview', 'gate'):
            for split in data[key]:
                for item in split:
                    x = item.instructions
                    assert not ((x[:, 4] == x[:, 5]) | ((x[:, 6] >= 0) & (x[:, 5] == x[:, 6]))).any()
                    assert not ((x[:, 0] >= 6) & (((x[:, 1]-x[:, 0]) % 4) == 2)).any()
    return checked, norm_error, case_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s4/pilot')
    args = parser.parse_args()
    out = args.output
    manifest, run = (read(out/f'{name}.json') for name in ('manifest', 'run'))
    assert run['complete'] and run['archive_verified']
    assert check_archive() == manifest['s3_sources']
    prototype, digest = load_prototype()
    assert digest == manifest['prototype_sha256']
    sources = [Path(__file__).with_name(name) for name in ('sakshi_s4_pilot.py', 's4_audit.py')]
    sources.append(ROOT/'src/sakshi/recursive/s4_proposal.py')
    assert {p.name: fingerprint(p) for p in sources} == manifest['source_sha256']
    total, examples = Counter(), []
    norm_error = 0.
    for seed in SEEDS:
        record, worst, example = check_seed(out, prototype, seed)
        total.update(record)
        norm_error = max(norm_error, worst)
        if example is not None:
            examples.append(example)
    assert norm_error < 1e-9 and total['episode_decisions'] == 276480
    for recipient in RECIPIENTS:
        data = read(out/f'transplant_{recipient}.json')
        assert data['recipient'] == recipient and data['donor'] in SEEDS
        for row in data['rows']:
            controls = row['controls']
            assert controls['fixed_es'] == controls['reset']
            norms0 = np.linalg.norm(np.asarray(controls['fixed_es']['slate']).reshape(4, -1), axis=1)
            for value in controls.values():
                norms1 = np.linalg.norm(np.asarray(value['slate']).reshape(4, -1), axis=1)
                assert np.allclose(norms0, norms1, atol=1e-9, rtol=0)
                assert value['selected'] == int(np.argmax(value['preview']))
                total['transplant_conditions'] += 1
    write(out/'validation.json', {'counts': dict(total), 'maximum_norm_error': norm_error,
                                  'fixed_es_reset_exact_match': True, 'incorrect_legal_token_examples': examples,
                                  'validated_archive': True})
    print(dict(total), f'maximum bounded norm error {norm_error:.3g}', flush=True)


if __name__ == '__main__':
    main()
