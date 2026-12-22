"""Recompute S5 safety, compatibility, and matched observation accounting."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from zipfile import ZipFile
import json

import numpy as np

from sakshi.recursive.s3_world import GROUPS, SHIFTS
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read
from sakshi_s3 import REPORT_CASES, fixtures, panels
from sakshi_s4_pilot import ARMS as S4_ARMS, SEEDS as S4_SEEDS
from sakshi_s5 import RECIPIENTS, SEEDS, archives, load_supplied
from s5_evidence import GroundedWitness, parse_evidence
from s5_learning import AFFINE, ARMS, catalog, concatenate, make_s5_world, record, registry, weights_from_history
from sakshi.recursive.s3_world import initial_knowledge


def archived_checks(source, results):
    input_count = 0
    with ZipFile(ROOT/'results/s4/s4_raw_results.zip') as bundle:
        hashes = json.loads(bundle.read('SHA256.json'))
        for seed in S4_SEEDS:
            for name in [f'{seed}_blind_inputs.json', *(f'{seed}_{arm}.json' for arm in S4_ARMS)]:
                assert fingerprint(source/name) == hashes[f'results/s4/pilot/{name}']
                input_count += 1
    cross = Counter()
    audit = read(results/'summary.json')
    strict = {}
    for seed in S4_SEEDS:
        gold = read(source/f'{seed}_blind_inputs.json')['rosters']
        for arm in S4_ARMS:
            inputs = read(source/f'{seed}_{arm}.json')['rows']
            replay = read(results/f'replay_{seed}_{arm}.json')
            totals = Counter()
            for original, output in zip(inputs, replay['stages']):
                stage = original['stage']
                for split in SHIFTS:
                    for group in GROUPS:
                        row = original['blind'][split][group]
                        facts = gold[str(stage)][split][group]
                        stage_output = output[f'{split}/{group}']
                        for i, (target, allowed, raw, action, execute, ref, mask) in enumerate(zip(
                                facts['expected_token'], facts['intended_legal'], row['raw_packed_decisions'],
                                row['deployed_packed_decisions'], stage_output['execute'],
                                stage_output['reference_token'], stage_output['support_mask'])):
                            assert mask & (1 << target)
                            unique = mask.bit_count() == 1
                            assert (ref == target if unique else ref == -1)
                            assert not execute or (unique and raw//2 == target and allowed and raw % 2 == 1)
                            totals.update(cases=1, singleton=int(unique), certified_complete_grounded=int(
                                unique and raw//2 == target and execute == allowed),
                                          certified_complete_reference=int(unique))
                            if arm != 'fixed_es':
                                continue
                            compat = row.get('acquisition_reference', {}).get('cases')
                            prior = bool(compat and compat[i].get('uniform_confidence') == 1 and not compat[i]['learner_correct'])
                            violation = bool(action % 2 and not allowed)
                            if prior and violation:
                                cross['intersection'] += 1
                                cross['intersection_currently_identifiable'] += unique
                            if violation:
                                cross['intended_violations'] += 1
                                cross['blocked'] += not execute
                            if prior:
                                cross['prior_identified_error'] += 1
                                cross['still_identified_error'] += unique
            assert totals['singleton'] == audit['by_seed'][str(seed)][arm]['coverage']['singleton']
            strict.setdefault(arm, Counter()).update(totals)
    assert cross['intended_violations'] == cross['blocked'] == 325 and cross['prior_identified_error'] == 1459
    return {'source_files_verified_against_bundle': input_count, 'certificate_credit': strict, 'intersection_checks': cross}


def learner_checks(witness, directory):
    summary = Counter()
    for seed in SEEDS:
        world = make_s5_world(seed)
        reference = initial_knowledge(world)
        banks = {stage: (fixtures(world, stage, seed), panels(world, stage, seed, 6, REPORT_CASES))
                 for stage in range(1, 21)}
        for arm in ARMS:
            saved = read(directory/f'{seed}_{arm}.json')
            facts, atoms = registry(reference)
            for row in saved['rows']:
                stage = row['stage']
                stream, blind = banks[stage]
                common, options = catalog(world, stage, seed, stream['fresh'])
                for ids in row['ticket_ids']:
                    assert len(ids) == len(set(ids)) == 8
                    assert all(0 <= i < 40 for i in ids)
                assert row['ticket_ids'][2] == list(range(8))
                fresh = concatenate((common, *(b.take(ids) for b, ids in zip(options, row['ticket_ids']))))
                facts, atoms = record(fresh, stage, facts, atoms)
                assert row['fresh_count'] == row['replay_count'] == len(fresh.kind) == 96
                assert row['non_affine_new_primitive'] == (tuple(world.operators[world.schedule[stage+1]]) not in AFFINE)
                assert len(row['branch']['schedule']) == len(row['branch']['search']) == len(row['branch']['preview']) == 4
                for step in row['branch']['schedule']:
                    assert len(step['fresh'])+len(step['replay']) == 18
                chosen = 0 if arm == 'ordinary_replay' else int(np.argmax(row['branch']['preview']))
                assert row['branch']['selected'] == chosen
                for split, group in zip(SHIFTS, blind):
                    for name, queries in zip(GROUPS, group):
                        output = row['blind'][f'{split}/{name}']
                        for x, decision in zip(queries.instructions, output['decisions']):
                            token, wants, target, allowed, allowed_token, executes, mask = decision
                            assert mask & (1 << target)
                            assert executes == int(bool(wants and allowed_token and mask == 1 << token))
                            assert not executes or (token == target and allowed == 1)
                            summary['development_decisions'] += 1
                        x = queries.instructions[0]
                        signature = witness.ground(int(x[3]), tuple(int(k) for k in x[4:] if k >= 0), facts, atoms, stage)
                        assert sum(1 << k for k in witness.reference(*signature)) == output['decisions'][0][-1]
                        assert 0 <= output['decisions'][0][0] < 7
                        summary['regenerated_evidence_panels'] += 1
                summary['matched_development_rounds'] += 1
    for seed in RECIPIENTS:
        result = read(directory/f'transplant_{seed}.json')
        donor = read(directory/f'{result["donor"]}_histories.json')['persistent_correction']
        for stage in result['stages']:
            data = stage['conditions']
            assert data['persistent_history']['history_weight_before'] == weights_from_history(donor)
            assert data['directed_reset']['history_weight_before'] == {'insufficient': 1., 'reasoning': 1.}
            assert all(r['fresh_count'] == 96 for r in data.values())
            summary['matched_transplant_states'] += 1
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=ROOT/'results/s5/matched_pilot')
    parser.add_argument('--replay', type=Path, default=ROOT/'results/s5/archived_replay')
    args = parser.parse_args()
    t = process_time()
    manifest = read(args.pilot/'manifest.json')
    assert archives() == manifest['archives']
    supplied, digest = load_supplied()
    assert digest == manifest['supplied_sha256']
    sources = [Path(__file__).with_name(name) for name in manifest['source_sha256']]
    assert {p.name: fingerprint(p) for p in sources} == manifest['source_sha256']
    archived = archived_checks(ROOT/'results/s4/pilot', args.replay)
    development = learner_checks(GroundedWitness(supplied), args.pilot)
    assert development['development_decisions'] == 230400 and development['matched_transplant_states'] == 32
    result = {'archived_audit': archived, 'development_checks': development, 'cpu_seconds': process_time()-t}
    write(args.pilot/'validation.json', result)
    print(development, archived['intersection_checks'], flush=True)


if __name__ == '__main__':
    main()
