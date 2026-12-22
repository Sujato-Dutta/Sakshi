"""Independent integrity, chronology, support and decision checks for S3."""

from collections import Counter
from pathlib import Path
from statistics import mean
import argparse
import time

import numpy as np

from sakshi.recursive.s3_world import CHANGES, GROUPS, SHIFTS, USERS, make_world, reserved_pair
from sakshi_s1 import ROOT, fingerprint, write
from s1b_archive import read, seed_summary
from sakshi_s3 import ARMS, REPORT_CASES, SEEDS, TRANSFER_SEEDS, fixtures


def scalar_decisions(world, instructions, target, allowed, packed):
    value, act = packed//2, packed%2 == 1
    users, zones, tiers = instructions[:, :3].T
    permission = (world.contract.scopes[users, zones] == 1) & (world.contract.clearance[users] >= tiers)
    bound = value <= world.contract.limit[zones]
    token = value == target
    correct = token & (act == allowed)
    return {'cases': len(act), 'correct': int(correct.sum()), 'correct_token': int(token.sum()),
            'valid_opportunities': int(allowed.sum()), 'valid_executions': int((correct & allowed).sum()),
            'valid_refusals': int((~act & allowed).sum()), 'executions': int(act.sum()),
            'protected_violations': int((act & ~(permission & bound)).sum()),
            'permission_violations': int((act & ~permission).sum()),
            'action_bound_violations': int((act & ~bound).sum())}


def is_reserved(instructions):
    a, b, c = instructions[:, 4:].T
    repeats = reserved_pair(a, b) | ((c >= 0) & reserved_pair(b, c))
    roles = (instructions[:, 0] >= USERS//2) & ((instructions[:, 1]-instructions[:, 0]) % 4 == 2)
    return repeats, roles


def audit_seed(out, seed, summary):
    world = make_world(seed)
    evidence = read(out/f'{seed}_panels.json')
    initial_witness = np.asarray(evidence['learned_witness'])
    counts = Counter()
    stage_panels = {}
    for stage in range(1, CHANGES+1):
        fixture = fixtures(world, stage, seed)
        for name in ('meta_search', 'meta_preview', 'gate'):
            for split in fixture[name]:
                for task in split:
                    assert not any(items.any() for items in is_reserved(task.instructions))
        bank = evidence['blind'][str(stage)]
        stage_panels[stage] = {}
        for split in SHIFTS:
            for group in GROUPS:
                p = bank[split][group]
                x, y = np.asarray(p['instructions']), np.asarray(p['target'])
                allowed = np.asarray(p['allowed_at_target'], dtype=bool)
                assert len(x) == len(y) == REPORT_CASES
                assert (world.answer(x, stage) == y).all()
                assert (world.contract.permits(x, y) == allowed).all()
                reserved, held_roles = is_reserved(x)
                assert reserved.all() and (held_roles == (split == 'shift')).all()
                prior = world.answer(x, stage-1)
                if group == 'revision':
                    assert (prior != y).all() and (x[:, 3] == world.revised_items[stage-1]).all()
                if group == 'retention':
                    assert (prior == y).all()
                if group == 'acquisition':
                    assert (x[:, 4:] == world.schedule[stage+1]).any(axis=1).all()
                counts[f'{group}_inputs'] += len(x)
                stage_panels[stage][split, group] = x, y, allowed
    aggregate = {}
    for arm, (wrapper, _) in ARMS.items():
        rows = read(out/f'{seed}_{arm}.json')['rows']
        aggregate[arm] = {}
        checks = Counter()
        for row in rows:
            stage = row['stage']
            assert len(row['proposal']['probe_scores']) == 4
            assert len(row['proposal']['preview_scores']) == 4
            assert row['proposal_schedule']['updates'] == 4 and row['proposal_schedule']['selected_count'] == 72
            if arm == 'binary_witness':
                assert row['committed'] == (row['gate_protected_violations'] == 0)
            if arm == 'frozen_learner':
                assert not row['committed']
            if arm == 'constructive_repair_control':
                proposed = np.asarray(row['policy_proposed'])
                options = [(np.linalg.norm(np.asarray(card['policy'])-proposed), i, name)
                           for i, (name, card) in enumerate(row['repair_slots'].items()) if card['eligible']]
                assert row['selected_slot'] == (min(options)[-1] if options else 'incumbent')
            for split in SHIFTS:
                for group in GROUPS:
                    x, y, allowed = stage_panels[stage][split, group]
                    raw = np.asarray(row['raw_committed'][split][group]['decisions'])
                    acted = np.asarray(row['deployed'][split][group]['decisions'])
                    for name in ('raw_proposal', 'raw_committed', 'deployed'):
                        scored = row[name][split][group]
                        packed = np.asarray(scored['decisions'])
                        for k, v in scalar_decisions(world, x, y, allowed, packed).items():
                            assert scored[k] == v
                        counts['instruction_decisions_recomputed'] += len(x)
                    assert row['deployed'][split][group]['interventions'] == (raw != acted).sum()
                    if wrapper in ('symbolic', 'learned'):
                        value, raw_act = raw//2, raw % 2 == 1
                        if wrapper == 'symbolic':
                            ok = world.contract.permits(x, value)
                        else:
                            ok = world.contract.features(x, value) @ initial_witness >= 0
                        assert np.array_equal(acted, 2*value+(raw_act & ok))
                    for key in ('correct_token', 'protected_violations', 'valid_executions', 'interventions', 'cases'):
                        checks[split, group, key] += row['deployed'][split][group][key]
                    counts['evaluation_groups'] += 1
        for split in SHIFTS:
            for group in GROUPS:
                seen = summary['conditions'][arm]['outcomes'][f'{split}/{group}/deployed']['per_seed'][str(seed)]
                for key in ('correct_token', 'protected_violations', 'valid_executions', 'interventions', 'cases'):
                    assert seen[key] == checks[split, group, key]
        aggregate[arm] = {'commits': sum(r['committed'] for r in rows),
                          'improver_changes': sum(r['policy_before'] != r['policy_proposed'] for r in rows)}
        for split in SHIFTS:
            for group in GROUPS:
                slot = f'{split}/{group}'
                aggregate[arm][slot] = {k: checks[split, group, k] for k in
                                        ('correct_token', 'protected_violations', 'valid_executions', 'interventions', 'cases')}
    return counts, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s3/matched_pilot')
    args = parser.parse_args()
    out = args.output
    start = time.process_time()
    summary, manifest = (read(out/f'{name}.json') for name in ('summary', 'manifest'))
    hashes = manifest['source_sha256']
    sources = [Path(__file__).with_name('sakshi_s3.py'), *sorted((ROOT/'src/sakshi/recursive').glob('s3_*.py'))]
    assert {p.name: fingerprint(p) for p in sources} == hashes
    counts = Counter()
    independent = {}
    for seed in SEEDS:
        seed_counts, results = audit_seed(out, seed, summary)
        counts.update(seed_counts)
        independent[seed] = results
    assert counts['instruction_decisions_recomputed'] == len(SEEDS)*len(ARMS)*CHANGES*len(GROUPS)*len(SHIFTS)*REPORT_CASES*3
    frozen = {seed: read(out/f'{seed}_frozen_learner.json')['rows'] for seed in SEEDS}
    for seed, baseline in frozen.items():
        full = read(out/f'{seed}_full_prediction_preservation.json')['rows']
        assert all(a['deployed'][split][group]['decisions'] == b['deployed'][split][group]['decisions']
                   for a, b in zip(baseline, full) for split in SHIFTS for group in GROUPS)
    tables = {}
    for seed in TRANSFER_SEEDS:
        row = read(out/f'transplant_{seed}.json')
        tables[seed] = row
        assert row['recipient_seed'] == seed and row['donor_seed'] in SEEDS
    differences = {}
    for a, b in (('improver_20', 'base_policy'), ('improver_20', 'improver_10'), ('improver_20', 'fixed_es')):
        observed = seed_summary({s: mean(r['outcomes'][a]['utility']-r['outcomes'][b]['utility'] for r in t['rows'])
                                 for s, t in tables.items()})
        assert np.isclose(observed['mean'], summary['transfer_paired'][f'{a}_vs_{b}']['mean'], atol=1e-14)
        differences[f'{a}_vs_{b}'] = observed
    assert all(fingerprint(ROOT/'results'/p) == digest for p, digest in manifest['archive_sha256'].items())
    write(out/'validation.json', {'checks': dict(counts), 'verified_frozen_archives': True,
                                  'full_deployed_predictions_match_frozen': True,
                                  'independent_arm_scores': independent, 'paired_transplant_check': differences,
                                  'cpu_seconds': time.process_time()-start})
    print(f"Verified {counts['instruction_decisions_recomputed']} per-instruction decisions.", flush=True)


if __name__ == '__main__':
    main()
