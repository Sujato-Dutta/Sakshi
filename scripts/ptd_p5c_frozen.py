"""P5-C1 frozen support traces and independent synchronous reference checks."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, SEEDS, hashes, scores
from ptd_p5b_worlds import load_backbone
from sakshi.reasoning.boolean import VARIABLES, reference_label, satisfiable, tensorize
from sakshi.reasoning.p5b_data import parse
from sakshi.reasoning.p5c_counterfactual import fork, propagate
from sakshi.reasoning.p5c_data import SPLITS, conflict_keys, distance, examples, implication_graph, reference, synchronous


ROUNDS = 12
BATCH = 12


def earliest(events):
    rounds = torch.arange(events.shape[-1], device=events.device)
    first = torch.where(events, rounds, events.shape[-1]).amin(-1)
    return torch.where(first == events.shape[-1], -1, first)


def branch_classes(branch):
    fails_positive, fails_negative = branch.unbind(-1)
    return torch.where(fails_negative & ~fails_positive, 0, torch.where(fails_positive & ~fails_negative, 1, 2))


def conflict_measures(predicted, exact, depth):
    forced = exact >= 0
    found = predicted >= 0
    timed = forced & found
    differences = predicted[timed] - exact[timed]
    return {'false_contradictions': int((~forced & found).sum()), 'missed_contradictions': int((forced & ~found).sum()),
            'expected_conflicts': int(forced.sum()), 'nonconflicting_branches': int((~forced).sum()),
            'timing_denominator': int(timed.sum()), 'exact_timing': int((differences == 0).sum()),
            'mean_absolute_timing_error': float(differences.abs().float().mean()) if timed.any() else None,
            'early_conflicts': int((differences < 0).sum()), 'late_conflicts': int((differences > 0).sum()),
            'by_path_length': {str(int(length)): {'expected': int((forced & (depth == length)).sum()),
                                                    'missed': int((forced & ~found & (depth == length)).sum()),
                                                    'exact': int((forced & found & (predicted == exact) & (depth == length)).sum())}
                               for length in depth[forced].unique()}}


def audit_reference():
    rng = np.random.default_rng(41739)
    counts = {'formulas': 0, 'signed_assumptions': 0, 'conflicts': 0}
    example_depths = set()
    for _ in range(900):
        size = int(rng.integers(3, 12))
        shape = int(rng.integers(size, 3 * size))
        clauses = tuple(map(tuple, (rng.integers(1, size + 1, size=(shape, 2)) *
                                   rng.choice((-1, 1), size=(shape, 2))).tolist()))
        if not satisfiable(clauses):
            continue
        counts['formulas'] += 1
        graph = implication_graph(clauses)
        for literal in range(-size, size + 1):
            if literal == 0:
                continue
            trace = synchronous(graph, literal, 2 * size)
            first = next((i for i, reached in enumerate(trace) if conflict_keys(reached)), None)
            depth = distance(graph, literal, -literal)
            expected = None if depth is None else (depth + 1) // 2
            if first != expected or (first is not None) != (reference_label(clauses, literal) == 1):
                raise RuntimeError('Path theorem, synchronous propagation and SCC disagree')
            counts['signed_assumptions'] += 1
            if first is not None:
                example_depths.add(depth)
                counts['conflicts'] += 1
    return {**counts, 'observed_path_lengths': sorted(example_depths)}


@torch.no_grad()
def run_split(model, examples_set, rounds, output, premise_units):
    reference_support, depth, exact = reference(examples_set, rounds, units=premise_units)
    trace_blocks, score_blocks, gold_blocks = [], [], []
    started = time.perf_counter()
    for start in range(0, len(examples_set), BATCH):
        premises, queries, gold = tensorize(examples_set[start:start + BATCH])
        instance, shape = fork(parse(premises, queries))
        trace = propagate(model.workspace, instance, rounds, premise_units=premise_units)[..., -1]
        trace_blocks.append(trace.reshape(*shape, rounds + 1, VARIABLES, 2))
        score_blocks.append(model(premises, queries, rounds))
        gold_blocks.append(gold)
    neural_progress = torch.cat(trace_blocks)
    support_positive = neural_progress > 0
    conflict_scores = neural_progress.amin(-1).amax(-1)
    targets = torch.cat(gold_blocks)
    np.savez_compressed(output, supports=neural_progress.numpy(), exact_supports=reference_support.numpy(),
                        contradiction_path_length=depth.numpy(), first_reference_conflict=exact.numpy(), labels=targets.numpy())
    metrics = {'inference_and_export_seconds': time.perf_counter() - started,
               'support_bit_disagreement': int((support_positive ^ reference_support).sum()),
               'support_bits': neural_progress.numel(), 'direct_readout': scores(torch.cat(score_blocks), targets),
               'reference': scores(torch.nn.functional.one_hot(branch_classes(exact >= 0), 3).float(), targets),
               'per_round_exact_conflicts': [int(reference_support[..., tick, :, :].all(-1).any(-1).sum())
                                             for tick in range(rounds + 1)], 'cuts': {}}
    for cutoff in (0., .5, .75):
        events = conflict_scores > cutoff
        predicted = earliest(events)
        labels = branch_classes(predicted >= 0)
        metrics['cuts'][str(cutoff)] = {**conflict_measures(predicted, exact, depth),
                                       **scores(torch.nn.functional.one_hot(labels, 3).float(), targets)}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5c/frozen')
    parser.add_argument('--eval-size', type=int, default=96)
    args = parser.parse_args()
    if args.eval_size < 1:
        parser.error('Evaluation size must be positive')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'manifest.json'
    source_files = [Path(__file__), *(ROOT / 'src/sakshi/reasoning').glob('p5c_*.py')]
    manifest = {'rounds': ROUNDS, 'batch': BATCH, 'eval_size': args.eval_size, 'seeds': list(SEEDS),
                'source_sha256': hashes(source_files),
                'checkpoint_sha256': {str(seed): hashlib.sha256((args.backbones / f'backbone_{seed}_variable.pt').read_bytes()).hexdigest()
                                      for seed in SEEDS}}
    cases_by_seed = {seed: {split: examples(seed + 200, split, args.eval_size) for split in SPLITS} for seed in SEEDS}
    manifest['data_sha256'] = {str(s): {k: fingerprint(v) for k, v in splits.items()} for s, splits in cases_by_seed.items()}
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        parser.error('Use a fresh directory when frozen inputs change')
    save(path, manifest)
    audit = audit_reference()
    rows = []
    for seed in SEEDS:
        model = load_backbone(args.backbones, seed)
        for split, items in cases_by_seed[seed].items():
            for premise_units in (False, True) if split == 'unit' else (False,):
                name = f'{seed}_{split}' + ('_premise_units' if premise_units else '')
                row_path = args.output / f'{name}.json'
                if row_path.exists():
                    rows.append(json.loads(row_path.read_text(encoding='utf-8')))
                    continue
                values = run_split(model, items, ROUNDS, args.output / f'{name}.npz', premise_units)
                row = {'seed': seed, 'split': split, 'premise_units_at_round_zero': premise_units, **values}
                save(row_path, row)
                rows.append(row)
                print(f'{name}: zero-cut macro={values["cuts"]["0.0"]["macro"]:.3f} '
                      f'other cuts={[round(values["cuts"][key]["macro"], 3) for key in ("0.5", "0.75")]}', flush=True)
    save(args.output / 'summary.json', {'reference_audit': audit, 'rows': rows})


if __name__ == '__main__':
    main()
