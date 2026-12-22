"""Per-family timing replay at the four-round phase budget."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, hashes
from ptd_p6a import EVAL_BATCH, ROUNDS, SEEDS, cpu_ms, evaluate
from sakshi.reasoning.p6a_data import FAMILIES, examples, tensorize
from sakshi.reasoning.p6a_model import ARMS, RelationalReasoner
from sakshi.reasoning.p6a_reference import boolean_label, modular_answers, offsets


def exact_labels(items):
    labels = []
    for item in items:
        if item.family == 'boolean':
            clauses, query = item.provenance
            label = boolean_label(clauses, query)
        elif item.family == 'cyclic':
            answers = modular_answers(len(item.nodes), item.provenance, 0, item.depth)
            value = int(item.query[2] + 1)
            label = 0 if answers == {value} else 2 if value in answers else 1
        else:
            actual, _ = offsets(len(item.nodes), item.provenance, 0)[item.depth]
            threshold = round(item.query[2] * 3)
            label = 0 if actual < threshold else 1 if actual > threshold else 2
        labels.append(label)
    return labels


def exact_profile(items):
    durations = []
    for _ in range(7):
        start = time.perf_counter_ns()
        labels = exact_labels(items)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    if labels != [item.label for item in items]:
        raise RuntimeError('Reference disagrees with stored labels')
    return statistics.median(durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p6a')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
    records = []
    for seed in SEEDS:
        models = {}
        for arm in ARMS:
            model = RelationalReasoner(arm).eval()
            model.load_state_dict(torch.load(args.output / f'{seed}_{arm}.pt', weights_only=True))
            models[arm] = model
        for family in FAMILIES:
            calibration = tensorize(examples(family, 'depth', seed + 600, EVAL_BATCH))
            items = examples(family, 'depth', seed + 100, protocol['eval_size'])
            if fingerprint(items) != protocol['eval_sha256'][str(seed)][family]['depth']:
                raise RuntimeError('Latency replay differs from the frozen evaluation')
            held_probe = tensorize(items[:EVAL_BATCH])
            target = cpu_ms(models['phase'], calibration, family, ROUNDS, 15)
            rows = {}
            for arm, model in models.items():
                options = (ROUNDS,) if arm == 'phase' else (1, 2, 3, 4, 5, 6, 8, 11, 15, 21, 30, 42)
                times = {n: cpu_ms(model, calibration, family, n, 5) for n in options}
                horizon = min(times, key=lambda n: abs(times[n] - target))
                rows[arm] = {'rounds': horizon, 'cpu_ms': cpu_ms(model, held_probe, family, horizon, 15),
                             'results': evaluate(model, items, budget=horizon)}
            records.append({'seed': seed, 'family': family, 'target_ms': target, 'neural': rows,
                            'symbolic_ms': exact_profile(items[:EVAL_BATCH])})
            print(seed, family, ' '.join(f'{arm}={row["results"]["macro"]:.3f}@{row["cpu_ms"]:.2f}ms'
                                        for arm, row in rows.items()), flush=True)
    save(args.output / 'latency_replay.json', {'per_batch': EVAL_BATCH, 'source_sha256': hashes([Path(__file__)]),
         'records': records})


if __name__ == '__main__':
    main()
