"""Replay the supplied PTD operators on the frozen P6-A cyclic benchmark."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch

from p6a_lab_structure import decode, expression_case, flatten, leaves, parse, paths
from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, hashes
from ptd_p6a import (
    AUX_WEIGHT, CONDITIONS, EVAL_BATCH, ROUNDS, SEEDS, TRAIN_BATCH, arm_of, cpu_ms, fit,
    latency_plan, operation_horizon, renaming,
)
from sakshi.reasoning.p6a_data import FAMILIES, SPLITS, examples, tensorize
from sakshi.reasoning.p6a_model import PAIR, WIDTHS, RelationalReasoner
from sakshi.reasoning.p6a_reference import modular_answers


OUTPUT = ROOT / 'results/p6a_operator_lab'
LAB = OUTPUT / 'reproduction/ptd_lab'
SUPPLIED = LAB.parent / 'supplied'
MODES = ('soft', 'phase', 'hard', 'clip', 'min')
CYCLIC = 'cyclic'
LUT_SERIAL = np.array([sum(1 << k for k in range(3) if any(
    a & (1 << i) and b & (1 << ((k - i) % 3)) for i in range(3))) for a in range(8) for b in range(8)])
LUT_PARALLEL = np.array([a & b for a in range(8) for b in range(8)])
BIT_VALUES = 1 << np.arange(3)
MASKS = (np.arange(8)[:, None] & BIT_VALUES) != 0


def sections(items, size=EVAL_BATCH):
    return [items[i:i + size] for i in range(0, len(items), size)]


def labels(mask):
    """P6-A ordering is entailed, forbidden, undecided."""
    return np.where(mask, np.where(mask.sum(-1, keepdims=True) == 1, 0, 2), 1)


@dataclass
class Fixture:
    item: object
    expr: object
    distance: int
    program: tuple
    masks: np.ndarray


def fixture(item):
    expr, distance = parse(item)
    program, masks = flatten(expr)
    return Fixture(item, expr, distance, program, masks)


def exact(item):
    # Original provenance uses the generator's unpermuted coordinates.
    answer = modular_answers(len(item.nodes), item.provenance, 0, item.depth)
    return np.isin(np.arange(3), sorted(answer))


def raw_exact(item):
    source, target, _ = item.query
    edges = [(edge.source, edge.target, np.flatnonzero(edge.mask)) for edge in decode(item)]
    answer = modular_answers(len(item.nodes), edges, source, target)
    return np.isin(np.arange(3), sorted(answer))


def grouped(fixtures):
    groups = defaultdict(list)
    for index, case in enumerate(fixtures):
        groups[case.program].append(index)
    return [(program, np.asarray(indices), np.stack([fixtures[i].masks for i in indices], axis=1))
            for program, indices in groups.items()]


def run_program(program, masks, weights, mode, forward):
    states = []
    for op, left, right in program:
        if op is None:
            states.append(masks[left])
        elif mode == 'lookup':
            table = LUT_SERIAL if op == 0 else LUT_PARALLEL
            key = 8 * (states[left] @ BIT_VALUES).astype(int) + (states[right] @ BIT_VALUES).astype(int)
            states.append(MASKS[table[key]])
        else:
            states.append(forward(states[left], states[right], weights[op], mode=mode))
    return np.asarray(states)


def predict(groups, weights, mode, forward, audit=False):
    count = sum(len(indices) for _, indices, _ in groups)
    output = np.empty((count, 3))
    worst = np.zeros(count)
    first_wrong = np.full(count, -1, dtype=int)
    for program, indices, masks in groups:
        states = run_program(program, masks, weights, mode, forward)
        output[indices] = states[-1]
        if audit:
            truth = run_program(program, masks, None, 'lookup', forward)
            worst[indices] = np.abs(states - truth).max(axis=(0, 2))
            wrong = np.any((states > .5) != truth, axis=-1)
            first_wrong[indices] = np.where(wrong.any(axis=0), wrong.argmax(axis=0), -1)
    return output, worst, first_wrong


def query_index(item):
    return int(item.query[2]) + 1


def scores(fixtures, truth, predicted):
    gold = labels(truth)
    queries = np.asarray([query_index(case.item) for case in fixtures])
    rows = np.arange(len(fixtures))
    actual = gold[rows, queries]
    correct = predicted[rows, queries] == actual
    exact_state = np.all((predicted != 1) == truth, axis=-1)
    exact_labels = (predicted == gold).all(axis=-1)
    n_entail = (predicted == 0).sum(axis=-1)
    n_forbid = (predicted == 1).sum(axis=-1)
    compatible = ((n_entail == 1) & (n_forbid == 2)) | ((n_entail == 0) & (n_forbid <= 1))
    class_accuracy = {str(k): float(correct[actual == k].mean()) if (actual == k).any() else None for k in range(3)}
    depth = np.asarray([case.item.depth for case in fixtures])
    return {
        'count': len(fixtures),
        'accuracy': float(correct.mean()),
        'macro': statistics.mean(v for v in class_accuracy.values() if v is not None),
        'class_accuracy': class_accuracy,
        'all_offset_macro': float(np.mean([(predicted[gold == k] == k).mean() for k in range(3)])),
        'exact_state': float(exact_state.mean()),
        'exact_labels': float(exact_labels.mean()),
        'consistent_predictions': float(compatible[:24].mean()),
        'all_cases_consistent': float(compatible.mean()),
        'by_depth': {str(int(d)): {'correct': int(correct[depth == d].sum()), 'count': int((depth == d).sum()),
                                   'exact': int(exact_state[depth == d].sum()),
                                   'strict_exact': int(exact_labels[depth == d].sum())} for d in np.unique(depth)},
        'first_failure_index': int(np.flatnonzero(~correct)[0]) if not correct.all() else None,
    }


def times_ms(fn, repeats=7):
    for _ in range(2):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return {'median': statistics.median(values), 'samples': values}


def cases_from_manifest(out):
    manifest = json.loads((ROOT / 'results/p6a/manifest.json').read_text(encoding='utf-8'))
    assert manifest['seeds'] == list(SEEDS) and manifest['conditions'] == list(CONDITIONS)
    assert manifest['rounds'] == ROUNDS and manifest['aux_weight'] == AUX_WEIGHT
    assert manifest['batch_size'] == TRAIN_BATCH and manifest['compare_batch_size'] == EVAL_BATCH
    steps, eval_size = manifest['steps'], manifest['eval_size']
    train, evaluation, probes, truth, mismatches = {}, {}, {}, {}, []
    coverage = {}
    for seed in SEEDS:
        train[seed] = {}
        evaluation[seed] = {}
        truth[seed] = {}
        coverage[seed] = {}
        for family in FAMILIES:
            bank = examples(family, 'train', seed, math.ceil(steps / len(FAMILIES)) * TRAIN_BATCH)
            assert fingerprint(bank) == manifest['train_sha256'][str(seed)][family]
            train[seed][family] = bank
        sets = {'train': train[seed][CYCLIC]}
        for split in SPLITS:
            items = examples(CYCLIC, split, seed + 100, eval_size)
            assert fingerprint(items) == manifest['eval_sha256'][str(seed)][CYCLIC][split]
            sets[split] = items
        probes[seed] = {family: examples(family, 'depth', seed + 200, EVAL_BATCH) for family in FAMILIES}
        for split, items in sets.items():
            records = []
            fixtures, expected = [], []
            pairs = Counter()
            primary_held = alternate_held = 0
            for index, item in enumerate(items):
                case = fixture(item)
                fixtures.append(case)
                y = exact(item)
                assert raw_exact(item).tolist() == y.tolist()
                assert labels(y)[query_index(item)] == item.label
                expected.append(y)
                routes = None
                try:
                    routes = paths(case.expr)
                except ValueError as exc:
                    mismatches.append({'seed': seed, 'split': split, 'index': index, 'reason': str(exc)})
                if routes is not None:
                    seen = []
                    for route in routes:
                        adjacent = [(a.mask.index(True), b.mask.index(True)) for a, b in zip(route, route[1:])
                                    if sum(a.mask) == sum(b.mask) == 1]
                        pairs.update(f'{a},{b}' for a, b in adjacent)
                        seen.append((1, 2) in adjacent)
                    primary_held += seen[0]
                    alternate_held += seen[1]
                records.append({'index': index, 'nodes': item.nodes, 'edges': item.edges, 'query': item.query,
                                'label': item.label, 'trace': item.trace, 'depth': item.depth,
                                'provenance': item.provenance, 'exact_mask': y.tolist(),
                                'shortest_path': case.distance, 'program': case.program,
                                'primitive_endpoints': [(edge.source, edge.target) for edge in leaves(case.expr)],
                                'primitive_masks': case.masks.astype(int).tolist(), 'two_route_compatible': routes is not None})
            coverage[seed][split] = {
                'cases': len(items), 'exact_parsed': len(fixtures),
                'two_route_compatible': sum(row['two_route_compatible'] for row in records),
                'distinct_raw_graph_query_records': len({(item.edges, item.query) for item in items}),
                'depth_counts': dict(Counter(item.depth for item in items)),
                'singleton_pairs_either_route': dict(pairs), 'primary_with_held_pair': primary_held,
                'alternate_with_held_pair': alternate_held,
                'min_operator_calls': min(len(case.masks) - 1 for case in fixtures),
                'max_operator_calls': max(len(case.masks) - 1 for case in fixtures),
            }
            out.mkdir(parents=True, exist_ok=True)
            save(out / f'{seed}_{split}.json', records)
            if split == 'train':
                train[seed][CYCLIC] = fixtures
            else:
                evaluation[seed][split] = fixtures
                truth[seed][split] = np.asarray(expected)
    save(out / 'coverage.json', coverage)
    save(out / 'direct_parser_rejections.json', mismatches)
    return manifest, train, evaluation, probes, truth


def certificate(weights, box):
    row = box(weights)
    table = np.zeros((2, 3, 3, 3), dtype=bool)
    for i in range(3):
        table[1, i, i, i] = True
        for j in range(3):
            table[0, i, j, (i + j) % 3] = True
    p = float(weights[table].min())
    q = float(weights[~table].max())
    return {'min_true_atom': p, 'max_false_atom': q, 'lower': row['lower'], 'upper': row['upper'],
            'margin': row['m'], 'delta': .05,
            # With both singleton inputs at .95, a correct positive noisy-OR
            # singleton cell is at most .95**2 even with a unit coefficient.
            'soft': False, 'phase': row['phase'], 'hard': row['hard'], 'clip': row['clip'],
            'min': Fraction(p) >= Fraction(19, 20) and Fraction(q) <= Fraction(1, 20),
            'min_threshold_exact_at_all_depths': p > .5 and q <= .5}


def train_operator(fixtures, seed, auxiliary, scalar_loss):
    """Original cyclic mini-batches, with the lab's continuous Adam update."""
    weights = np.random.default_rng(seed).normal(0, .2, (2, 3, 3, 3))
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    history = []
    target_permutation = np.array([1, 0, 2])
    start = time.perf_counter()
    for t, group in enumerate(sections(fixtures, TRAIN_BATCH), 1):
        # Bucketing preserves one gradient update per original variable-depth batch.
        by_shape = defaultdict(list)
        for case in group:
            by_shape[tuple(map(len, paths(case.expr)))].append(case)
        loss = aux_loss = 0.
        gradient = np.zeros_like(weights)
        for lengths, members in by_shape.items():
            arrays = [np.stack([[leaf.mask for leaf in paths(case.expr)[i]] for case in members], axis=1)
                      for i in range(2)]
            query = np.array([query_index(case.item) for case in members])
            final = target_permutation[[case.item.label for case in members]]
            value, grad = scalar_loss(weights, arrays, query, final)
            loss += len(members) * value / len(group)
            gradient += len(members) * grad / len(group)
            if auxiliary:
                assert lengths[0] == lengths[1] and all(case.distance == lengths[0] for case in members)
                for r in range(3):
                    trace = np.array([case.item.trace[r] for case in members])
                    ready = np.array([case.distance <= 2 ** (r + 1) for case in members])
                    assert np.all(trace[~ready] == 2)
                    if ready.any():
                        weight = int(ready.sum()) / (3 * len(group))
                        value, grad = scalar_loss(weights, [a[:, ready] for a in arrays], query[ready],
                                                  target_permutation[trace[ready]])
                        aux_loss += weight * value
                        gradient += AUX_WEIGHT * weight * grad
        assert np.isfinite(gradient).all()
        first = .9 * first + .1 * gradient
        second = .999 * second + .001 * gradient * gradient
        weights -= .1 * first / (1 - .9**t) / (np.sqrt(second / (1 - .999**t)) + 1e-8)
        history.append({'step': t, 'final_loss': loss, 'trace_loss': aux_loss if auxiliary else None,
                        'objective': loss + AUX_WEIGHT * aux_loss})
    from scipy.special import expit

    return expit(weights), {'seconds': time.perf_counter() - start, 'history': history}


def supplied_weights():
    weights, excluded = {}, []
    for name in ('single_weights', 'weights', 'probe_weights'):
        with np.load(SUPPLIED / f'{name}.npz', allow_pickle=False) as arrays:
            for key in arrays.files:
                value = arrays[key]
                tag = f'{name}/{key}'
                if value.shape == (2, 3, 3, 3):
                    weights[tag] = value
                else:
                    excluded.append({'checkpoint': tag, 'shape': value.shape, 'reason': 'S3 weights require six atomic labels'})
    return weights, excluded


def renamed(item):
    n = len(item.nodes)
    i, j, context = item.query
    return item._replace(nodes=item.nodes[::-1], edges=tuple((n - 1 - a, n - 1 - b, k, v)
                                                             for a, b, k, v in item.edges),
                         query=(n - 1 - i, n - 1 - j, context))


def direct_solver_stats(weights, evaluation, truth, deploy):
    try:
        rules = deploy.compile_rules(weights)
    except ValueError as exc:
        return {'compile_error': str(exc), 'cases': sum(len(cases) for groups in evaluation.values()
                                                        for cases in groups.values()), 'successful_solves': 0}
    result = {}
    for seed, group in evaluation.items():
        for split, fixtures in group.items():
            exact_count = covered = 0
            rejected = Counter()
            for case, gold in zip(fixtures, truth[seed][split]):
                try:
                    simple_routes = paths(case.expr)
                    edges = [(leaf.source, leaf.target, leaf.mask) for route in simple_routes for leaf in route]
                    result_mask = deploy.solve(rules, edges, *case.item.query[:2])
                except ValueError as exc:
                    rejected[str(exc)] += 1
                    continue
                exact_count += np.array_equal(result_mask, gold)
                covered += 1
            result[f'{seed}_{split}'] = {'cases': len(fixtures), 'successful_solves': covered,
                                        'exact_count': exact_count, 'rejected': dict(rejected)}
    return result


def run_operators(out, train, evaluation, truth):
    # These source files are the unmodified archive replay in an isolated folder.
    sys.path.insert(0, str(LAB))
    import deploy
    from experiment import forward
    from single_query import scalar_loss
    from verify import box

    groups, summary = {}, {}
    timings = {}
    for seed in SEEDS:
        for split in SPLITS:
            cases = evaluation[seed][split]
            group = grouped(cases)
            groups[seed, split] = group
            assert np.array_equal(predict(group, None, 'lookup', forward)[0], truth[seed][split])
            for case in cases:
                other = fixture(renamed(case.item))
                assert other.program == case.program and np.array_equal(other.masks, case.masks)
        for case in train[seed][CYCLIC]:
            assert predict(grouped([case]), None, 'lookup', forward)[0].tolist()[0] == exact(case.item).tolist()

    def measure(cases, weights, mode):
        items = [case.item for case in cases]
        group = grouped(cases)
        query = np.array([query_index(item) for item in items])

        def classify(prepared):
            values = predict(prepared, weights, mode, forward)[0]
            return labels(values > .5)[np.arange(len(items)), query]

        core = times_ms(lambda: classify(group))
        total = times_ms(lambda: classify(grouped([fixture(item) for item in items])))
        return {'batch_size': len(items), 'kernel_ms': core, 'records_to_output_ms': total}

    def evaluate_checkpoint(tag, weights, seeds, modes, stage):
        stored = {}
        outcomes = {}
        for seed in seeds:
            outcomes[str(seed)] = {}
            for split in SPLITS:
                cases = evaluation[seed][split]
                methods = {}
                for mode in modes:
                    state, worst, first = predict(groups[seed, split], weights, mode, forward, mode != 'lookup')
                    stored[f'{seed}_{split}_{mode}_state'] = state
                    stored[f'{seed}_{split}_{mode}_worst_internal_error'] = worst
                    stored[f'{seed}_{split}_{mode}_first_wrong_node'] = first
                    row = scores(cases, truth[seed][split], labels(state > .5))
                    row['worst_endpoint_error'] = float(np.abs(state - truth[seed][split]).max())
                    row['within_box_all_operations'] = int((worst <= .05 + 1e-12).sum())
                    row['exact_all_operations'] = int((first < 0).sum())
                    if split == 'depth':
                        row['timing'] = measure(cases[:EVAL_BATCH], weights, mode)
                    methods[mode] = row
                outcomes[str(seed)][split] = methods
        slug = tag.replace('/', '__')
        np.savez_compressed(out / f'{slug}.npz', **stored)
        summary[tag] = {'stage': stage, 'results': outcomes, 'prediction_file': f'{slug}.npz'}
        if weights is not None:
            summary[tag]['certificate'] = certificate(weights, box)
            summary[tag]['supplied_deploy'] = direct_solver_stats(weights, evaluation, truth, deploy)
        if stage != 'supplied':
            print(f'{stage} {tag} complete', flush=True)

    evaluate_checkpoint('exact_lookup', None, SEEDS, ('lookup',), 'reference')
    for seed in SEEDS:
        items = [case.item for case in evaluation[seed]['depth'][:EVAL_BATCH]]
        timings[str(seed)] = {'preprocessing_ms': times_ms(lambda: grouped([fixture(item) for item in items])),
                              'backtracking_ms': times_ms(lambda: [raw_exact(item) for item in items])}
    supplied, excluded = supplied_weights()
    for index, (tag, weights) in enumerate(supplied.items(), 1):
        evaluate_checkpoint(tag, weights, SEEDS, MODES, 'supplied')
        if index % 12 == 0:
            print(f'{index}/{len(supplied)} supplied checkpoints replayed', flush=True)
    save(out / 'supplied_summary.json', {'checkpoints': summary, 'excluded': excluded, 'timings': timings})

    retrained, logs = {}, {}
    for seed in SEEDS:
        for auxiliary in (False, True):
            tag = f'{seed}_{"endpoint_aux" if auxiliary else "endpoint"}'
            weights, log = train_operator(train[seed][CYCLIC], seed, auxiliary, scalar_loss)
            evaluate_checkpoint(tag, weights, (seed,), MODES, 'retrained')
            retrained[tag] = weights
            logs[tag] = log
    np.savez_compressed(out / 'retrained_weights.npz', **retrained)
    save(out / 'training.json', logs)
    save(out / 'summary.json', {'checkpoints': summary, 'excluded': excluded, 'timings': timings})


@torch.inference_mode()
def neural_predictions(model, items, profile, budget, field):
    output, calls, rates = [], 0, []
    head = model.interfaces[CYCLIC].head
    readout_input = None

    def remember_readout(_module, inputs):
        nonlocal readout_input
        readout_input = inputs[0]

    with head.register_forward_pre_hook(remember_readout):
        for group in sections(items):
            original = tensorize(group)
            rounds = operation_horizon(model.arm, original.node.shape[1]) if profile == 'operations' else budget
            calls += rounds * len(group)
            values, alpha = model(original, CYCLIC, rounds, field=field, diagnose=model.arm == 'phase')
            rates.extend(alpha)
            # Only the readout observes the queried offset. Reuse the same
            # final processor state when testing the other two offsets.
            features = readout_input[:, None, :-1].expand(-1, 3, -1)
            contexts = torch.arange(-1, 2, dtype=features.dtype)[None, :, None].expand(len(group), -1, -1)
            all_offsets = head(torch.cat((features, contexts), dim=-1))
            indices = torch.arange(len(group))
            all_offsets[indices, original.context[:, 0].long() + 1] = values[:, -1]
            output.append(all_offsets.numpy())
    return (np.concatenate(output), {'mean_rounds': calls / len(items),
                                     'positive_alpha': statistics.mean(rates) if rates else None})


def evaluate_baseline(model, seed, condition, variant, evaluation, truth, probes, reference, out):
    parsed = variant == 'matched'
    groups = {split: [expression_case(case.item, case.expr) if parsed else case.item for case in cases]
              for split, cases in evaluation[seed].items()}
    probe_batches = {family: tensorize([expression_case(item, parse(item)[0]) for item in items]
                                       if parsed and family == CYCLIC else items) for family, items in probes[seed].items()}
    target_ms = statistics.median(cpu_ms(reference, batch, family, ROUNDS, 13)
                                  for family, batch in probe_batches.items())
    horizon = latency_plan(model, probe_batches, target_ms)
    profiles = [('rounds', ROUNDS, None), ('operations', ROUNDS, None), ('latency', horizon, None)]
    outcomes, raw = {}, {}
    for split, items in groups.items():
        outcomes[split] = {}
        predictions = {}
        choices = profiles + ([('field_off_replay', ROUNDS, 'continuous')]
                              if model.arm == 'phase' and split != 'id' else [])
        for profile, rounds, field in choices:
            adaptive = profile == 'operations' and model.arm not in ('continuous', 'phase')
            key = ('operations', field) if adaptive else (rounds, field)
            if key not in predictions:
                predictions[key] = neural_predictions(model, items, profile, rounds, field)
            logits, stats = predictions[key]
            raw[f'{split}_{profile}'] = logits
            outcomes[split][profile] = {**scores(evaluation[seed][split], truth[seed][split], logits.argmax(-1)), **stats}
    depth = groups['depth'][:EVAL_BATCH]
    batch = tensorize(depth)
    item_records = [case.item for case in evaluation[seed]['depth'][:EVAL_BATCH]]
    width = WIDTHS[model.arm]
    n = batch.node.shape[1]

    @torch.no_grad()
    def from_records():
        items = [expression_case(item, parse(item)[0]) for item in item_records] if parsed else item_records
        return model(tensorize(items), CYCLIC, ROUNDS)[0][:, -1].argmax(-1)

    @torch.no_grad()
    def from_tensor():
        return model(batch, CYCLIC, ROUNDS)[0][:, -1].argmax(-1)

    timing = {'batch_size': len(depth), 'padded_nodes': n, 'kernel_ms': times_ms(from_tensor),
              'records_to_output_ms': times_ms(from_records),
              'calibration_target_ms': target_ms, 'calibrated_rounds': horizon,
              'calibrated_ms': cpu_ms(model, batch, CYCLIC, horizon),
              'state_bytes_per_graph': 4 * (n * n if model.arm in PAIR else n) * width}
    slug = f'{variant}_{seed}_{condition}'
    np.savez_compressed(out / f'{slug}.npz', **raw)
    return {'seed': seed, 'variant': variant, 'condition': condition, 'results': outcomes, 'timing': timing,
            'symmetry': renaming(model, tensorize(groups['structure'][:EVAL_BATCH]), CYCLIC),
            'prediction_file': f'{slug}.npz'}


def run_baselines(out, train, evaluation, probes, truth):
    summary = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        reference = RelationalReasoner('continuous').eval()
        cyclic = [expression_case(case.item, case.expr) for case in train[seed][CYCLIC]]
        banks = {family: list(map(tensorize, sections(cyclic if family == CYCLIC else train[seed][family], TRAIN_BATCH)))
                 for family in FAMILIES}
        training = [(family, banks[family][index]) for index in range(len(banks[CYCLIC])) for family in FAMILIES]
        for condition in CONDITIONS:
            for variant in ('original', 'matched'):
                key = f'{variant}_{seed}_{condition}'
                row_path = out / f'{key}.json'
                if row_path.exists():
                    summary.append(json.loads(row_path.read_text(encoding='utf-8')))
                    continue
                if variant == 'original':
                    model = RelationalReasoner(arm_of(condition)).eval()
                    state = torch.load(ROOT / f'results/p6a/{seed}_{condition}.pt', map_location='cpu', weights_only=True)
                    model.load_state_dict(state)
                    train_stats = None
                else:
                    model, train_stats = fit(condition, seed, training)
                    torch.save(model.state_dict(), out / f'{key}.pt')
                row = evaluate_baseline(model, seed, condition, variant, evaluation, truth, probes, reference, out)
                row['training'] = train_stats
                if variant == 'original':
                    archived = json.loads((ROOT / f'results/p6a/{seed}_{condition}.json').read_text(encoding='utf-8'))
                    for split in SPLITS:
                        for profile in ('rounds', 'operations'):
                            expected = archived['results'][CYCLIC][split][profile]['macro']
                            assert abs(row['results'][split][profile]['macro'] - expected) < 1e-12
                save(row_path, row)
                summary.append(row)
                print(f'{key}: depth macro {row["results"]["depth"]["rounds"]["macro"]:.4f}', flush=True)
    save(out / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('operators', 'baselines', 'validate'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest, train, evaluation, probes, truth = cases_from_manifest(OUTPUT / 'fixtures')
    save(OUTPUT / 'manifest.json', {
        'original_p6a': manifest, 'python': sys.version, 'numpy': np.__version__, 'torch': str(torch.__version__),
        'platform': platform.platform(), 'processor': platform.processor(), 'cpu_threads': 1,
        'source_sha256': hashes((Path(__file__), Path(__file__).with_name('p6a_lab_structure.py'))),
        'operator_train_updates': manifest['steps'] // len(FAMILIES),
        'operator_train_batch': TRAIN_BATCH, 'operator_modes': MODES, 'operator_flow_time': 2,
    })
    if args.stage == 'operators':
        out = OUTPUT / 'operators'
        out.mkdir(exist_ok=True)
        run_operators(out, train, evaluation, truth)
    elif args.stage == 'baselines':
        out = OUTPUT / 'baselines'
        out.mkdir(exist_ok=True)
        run_baselines(out, train, evaluation, probes, truth)
    else:
        print('Original input fingerprints, raw edge semantics, and all generated labels verified.', flush=True)


if __name__ == '__main__':
    main()
