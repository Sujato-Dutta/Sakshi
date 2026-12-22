"""P6-A paired CPU development across three relational families."""

import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from ptd_p5a import fingerprint, peak_rss_mib, save
from ptd_p5b_backbone import ROOT, hashes
from sakshi.reasoning.p6a_data import FAMILIES, SPLITS, examples, tensorize
from sakshi.reasoning.p6a_model import ARMS, PAIR, WIDTHS, RelationalReasoner
from sakshi.reasoning.p6a_reference import audit_reference


SEEDS = (1801, 1802, 1803)
CONDITIONS = (*ARMS, 'continuous_aux', 'phase_aux')
ROUNDS = 4
TRAIN_BATCH = 9
EVAL_BATCH = 12
AUX_WEIGHT = .4
MAX_ROUNDS = 20


def arm_of(condition):
    return condition.removesuffix('_aux')


def batches(items, size):
    return [tensorize(items[i:i + size]) for i in range(0, len(items), size)]


def training_batches(seed, steps, allowed=FAMILIES):
    by_family = {family: examples(family, 'train', seed, math.ceil(steps / len(allowed)) * TRAIN_BATCH)
                 for family in allowed}
    bank = {family: batches(items, TRAIN_BATCH) for family, items in by_family.items()}
    sequence = [(allowed[i % len(allowed)], bank[allowed[i % len(allowed)]][i // len(allowed)]) for i in range(steps)]
    return sequence, {family: fingerprint(items) for family, items in by_family.items()}


def round_macs(arm, n):
    h = WIDTHS[arm]
    if arm in PAIR:
        extra = 2 * n * n * h * h + 3 * n**3 * h if arm == 'edge_transformer' else n**3 * h
        return 15 * n * n * h * h + extra
    if arm == 'gnn':
        return 4 * n * n * h * h + 9 * n * h * h
    if arm == 'looped':
        return 8 * n * h * h + 2 * n * n * h + 3 * n * n * h
    return 10 * n * h * h + n * n * h


def operation_horizon(arm, n):
    return min(MAX_ROUNDS, max(1, round(ROUNDS * round_macs('continuous', n) / round_macs(arm, n))))


def fit(condition, seed, training, model=None):
    arm = arm_of(condition)
    if model is None:
        torch.manual_seed(seed)
        model = RelationalReasoner(arm)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.003)
    start = time.perf_counter()
    for index, (family, batch) in enumerate(training):
        # Expose the controls to long computation budgets during training as well as evaluation.
        rounds = ROUNDS if index % 4 else operation_horizon(arm, batch.node.shape[1])
        logits, _ = model(batch, family, rounds)
        loss = F.cross_entropy(logits[:, -1], batch.labels)
        if condition.endswith('_aux'):
            count = min(rounds - 1, batch.trace.shape[1])
            target = batch.trace[:, :count]
            active = target >= 0
            if active.any():
                loss = loss + AUX_WEIGHT * F.cross_entropy(logits[:, :count][active], target[active])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), {'train_s': time.perf_counter() - start, 'final_loss': float(loss.detach()),
                          'parameters': sum(p.numel() for p in model.parameters()),
                          'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


@torch.no_grad()
def evaluate(model, items, profile='rounds', budget=ROUNDS, *, field=None, family=None):
    family = items[0].family if family is None else family
    calls, predicted, gold, alpha_rate = 0, [], [], []
    for batch in batches(items, EVAL_BATCH):
        rounds = operation_horizon(model.arm, batch.node.shape[1]) if profile == 'operations' else budget
        values, rates = model(batch, family, rounds, field=field, diagnose=model.arm == 'phase')
        calls += rounds * len(batch.labels)
        predicted.extend(values[:, -1].argmax(-1).tolist())
        gold.extend(batch.labels.tolist())
        alpha_rate.extend(rates)
    by_label = {str(label): [int(p == a) for p, a in zip(predicted, gold) if a == label] for label in range(3)}
    by_depth = {str(depth): [int(p == a) for p, a, case in zip(predicted, gold, items) if case.depth == depth]
                for depth in {q.depth for q in items}}
    failed = next(({'nodes': case.nodes, 'edges': case.edges, 'query': case.query, 'label': a, 'prediction': p,
                    'depth': case.depth, 'source_constraints': case.provenance}
                   for p, a, case in zip(predicted, gold, items) if p != a), None)
    return {'macro': statistics.mean(statistics.mean(group) for group in by_label.values() if group),
            'class_accuracy': {k: statistics.mean(v) if v else None for k, v in by_label.items()},
            'by_depth': {k: {'correct': sum(v), 'count': len(v)} for k, v in by_depth.items()},
            'mean_rounds': calls / len(items), 'positive_alpha': statistics.mean(alpha_rate) if alpha_rate else None,
            'first_failure': failed}


@torch.no_grad()
def cpu_ms(model, batch, family, rounds, repeats=7):
    for _ in range(2):
        model(batch, family, rounds)
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model(batch, family, rounds)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def latency_plan(model, probes, target):
    if model.arm in ('continuous', 'phase'):
        return ROUNDS
    horizons = (1, 2, 4, 6, 9, 13, 20)
    measured = {steps: statistics.median(cpu_ms(model, batch, family, steps, 5) for family, batch in probes.items())
                for steps in horizons}
    return min(measured, key=lambda horizon: abs(measured[horizon] - target))


@torch.no_grad()
def renaming(model, batch, family):
    order = torch.arange(batch.node.shape[1]).flip(0)
    renamed = batch._replace(node=batch.node[:, order], edge=batch.edge[:, order][:, :, order], mask=batch.mask[:, order],
                             query=order[batch.query])
    first, _ = model(batch, family, ROUNDS)
    second, _ = model(renamed, family, ROUNDS)
    return {'max_abs_error': float((first - second).abs().max()),
            'prediction_agreement': float((first[:, -1].argmax(-1) == second[:, -1].argmax(-1)).float().mean())}


@torch.no_grad()
def hypothesis_consistency(model, items):
    family = items[0].family
    if family == 'cyclic':
        queries = [item._replace(query=(*item.query[:2], float(offset - 1))) for item in items for offset in range(3)]
        labels = []
        for batch in batches(queries, EVAL_BATCH):
            values, _ = model(batch, family, ROUNDS)
            labels.extend(values[:, -1].argmax(-1).tolist())
        checks = []
        for index in range(0, len(labels), 3):
            row = labels[index:index + 3]
            checks.append((row.count(0) == 1 and row.count(1) == 2) or (row.count(0) == 0 and row.count(2) >= 2))
    else:
        mirror = [item._replace(query=(item.query[0], item.query[1], 1. - item.query[2])) if family == 'boolean'
                  else item._replace(query=(item.query[1], item.query[0], -item.query[2])) for item in items]
        checks = []
        exchange = torch.tensor([1, 0, 2])
        for original, switched in zip(batches(items, EVAL_BATCH), batches(mirror, EVAL_BATCH)):
            first, _ = model(original, family, ROUNDS)
            second, _ = model(switched, family, ROUNDS)
            checks.extend((exchange[first[:, -1].argmax(-1)] == second[:, -1].argmax(-1)).tolist())
    return statistics.mean(checks)


def scaled_batch(n):
    from sakshi.reasoning.p6a_data import Batch, EDGE_WIDTH, NODE_WIDTH

    generator = torch.Generator().manual_seed(2001)
    nodes = torch.randn(2, n, NODE_WIDTH, generator=generator)
    edges = torch.zeros(2, n, n, EDGE_WIDTH)
    i = torch.arange(n - 1)
    edges[:, i, i + 1, 1] = edges[:, i + 1, i, 1] = 1.
    return Batch(nodes, edges, torch.ones(2, n, dtype=torch.bool), torch.tensor([[0, n - 1]] * 2),
                 torch.zeros(2, 1), torch.zeros(2, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long))


def performance(model):
    rows = []
    for n in (8, 16, 24, 32):
        h = WIDTHS[model.arm]
        live_state = (n * n if model.arm in PAIR else n) * h
        composition_scratch = n**3 if model.arm == 'edge_transformer' else n * n * h
        rows.append({'nodes': n, 'cpu_ms_batch2': cpu_ms(model, scaled_batch(n), 'cyclic', ROUNDS, 11),
                     'state_bytes_per_graph': 4 * live_state, 'triangular_or_pair_scratch_lower_bound_bytes': 4 * composition_scratch,
                     'round_macs_estimate': round_macs(model.arm, n)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p6a')
    parser.add_argument('--steps', type=int, default=180)
    parser.add_argument('--eval-size', type=int, default=60)
    args = parser.parse_args()
    if args.steps < 1 or args.eval_size < 3:
        parser.error('Use positive steps and at least three evaluation examples')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'manifest.json'
    data, training = {}, {}
    for seed in SEEDS:
        training[seed], training_hashes = training_batches(seed, args.steps)
        data[seed] = {family: {split: examples(family, split, seed + 100, args.eval_size) for split in SPLITS} for family in FAMILIES}
        training[seed] = (training[seed], training_hashes)
    manifest = {'seeds': list(SEEDS), 'conditions': list(CONDITIONS), 'steps': args.steps, 'eval_size': args.eval_size,
                'rounds': ROUNDS, 'aux_weight': AUX_WEIGHT, 'operation_round_cap': MAX_ROUNDS, 'batch_size': TRAIN_BATCH,
                'compare_batch_size': EVAL_BATCH, 'torch': str(torch.__version__), 'platform': platform.platform(),
                'source_sha256': hashes([Path(__file__), *(ROOT / 'src/sakshi/reasoning').glob('p6a_*.py')]),
                'train_sha256': {str(seed): training[seed][1] for seed in SEEDS},
                'eval_sha256': {str(seed): {family: {split: fingerprint(items) for split, items in group.items()}
                                           for family, group in data[seed].items()} for seed in SEEDS}}
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        parser.error('Use the frozen inputs or a new output directory')
    save(path, manifest)
    proof = audit_reference()
    rows = []
    for seed in SEEDS:
        probes = {family: tensorize(examples(family, 'depth', seed + 200, EVAL_BATCH)) for family in FAMILIES}
        torch.manual_seed(seed)
        reference = RelationalReasoner('continuous').eval()
        target = statistics.median(cpu_ms(reference, batch, family, ROUNDS, 13) for family, batch in probes.items())
        for condition in CONDITIONS:
            row_path = args.output / f'{seed}_{condition}.json'
            ckpt = args.output / f'{seed}_{condition}.pt'
            if row_path.exists() and ckpt.exists():
                rows.append(json.loads(row_path.read_text(encoding='utf-8')))
                continue
            model, stats = fit(condition, seed, training[seed][0])
            horizon = latency_plan(model, probes, target)
            outcomes = {}
            for family, group in data[seed].items():
                outcomes[family] = {}
                for split, items in group.items():
                    fixed = evaluate(model, items)
                    at_latency = fixed if horizon == ROUNDS else evaluate(model, items, budget=horizon)
                    entry = {'rounds': fixed, 'latency': at_latency, 'operations': evaluate(model, items, 'operations')}
                    if model.arm == 'phase' and split != 'id':
                        entry['field_off_replay'] = evaluate(model, items, field='continuous')
                    outcomes[family][split] = entry
            timings = {family: {'fixed_ms': cpu_ms(model, tensorize(group['depth'][:EVAL_BATCH]), family, ROUNDS),
                                'matched_ms': cpu_ms(model, tensorize(group['depth'][:EVAL_BATCH]), family, horizon)}
                       for family, group in data[seed].items()}
            row = {'seed': seed, 'condition': condition, 'training': stats, 'horizon': horizon,
                   'calibration_target_ms': target, 'timings': timings, 'results': outcomes,
                   'symmetry': {family: renaming(model, tensorize(group['structure'][:EVAL_BATCH]), family)
                                for family, group in data[seed].items()},
                   'consistent_predictions': {family: hypothesis_consistency(model, group['structure'][:24])
                                              for family, group in data[seed].items()},
                   'process_peak_rss_mib': peak_rss_mib(), 'scaling': performance(model) if seed == SEEDS[0] else None}
            torch.save(model.state_dict(), ckpt)
            save(row_path, row)
            rows.append(row)
            print(f'{seed} {condition} held-out depth ' + ' '.join(f'{f}={outcomes[f]["depth"]["rounds"]["macro"]:.3f}'
                                                                  for f in FAMILIES), flush=True)
    means = {arm: {family: {split: {profile: statistics.mean(row['results'][family][split][profile]['macro']
                                                             for row in rows if row['condition'] == arm)
                                     for profile in ('rounds', 'latency', 'operations')}
                            for split in SPLITS} for family in FAMILIES} for arm in CONDITIONS}
    save(args.output / 'summary.json', {'reference': proof, 'means': means, 'rows': rows})


if __name__ == '__main__':
    main()
