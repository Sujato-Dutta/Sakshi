"""Fixed-budget learnability and input-shortcut diagnostics for the P6-A pilot."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, hashes
from ptd_p6a import SEEDS, evaluate, fit, training_batches
from sakshi.reasoning.p6a_data import FAMILIES, SPLITS, examples


EXTENDED_STEPS = 720
EXTENDED_ARMS = ('unary', 'looped', 'continuous', 'phase')


def syntax_shortcut(family, seed, count):
    items = examples(family, 'train', seed, count)
    frequencies = defaultdict(Counter)
    sizes = defaultdict(Counter)
    for item in items:
        context = item.query[2]
        frequencies[context][item.label] += 1
        sizes[(context, len(item.nodes))][item.label] += 1
    fallback = Counter(item.label for item in items)

    def predict(item, size=False):
        context = item.query[2]
        votes = sizes.get((context, len(item.nodes))) if size else None
        return (votes or frequencies.get(context) or fallback).most_common(1)[0][0]

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p6a')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.output / 'manifest.json').read_text(encoding='utf-8'))
    seed = SEEDS[0]
    training, data_hashes = training_batches(seed, EXTENDED_STEPS)
    data = {family: {split: examples(family, split, seed + 100, protocol['eval_size']) for split in SPLITS}
            for family in FAMILIES}
    expected = protocol['eval_sha256'][str(seed)]
    if {family: {split: fingerprint(items) for split, items in per_split.items()} for family, per_split in data.items()} != expected:
        raise RuntimeError('Diagnostics differ from the frozen primary evaluation')
    shortcuts = {}
    for family, group in data.items():
        predict = syntax_shortcut(family, seed, protocol['steps'] * protocol['batch_size'] // len(FAMILIES))
        shortcuts[family] = {split: {mode: sum(predict(item, size=mode == 'context_size') == item.label for item in items) / len(items)
                                     for mode in ('context', 'context_size')} for split, items in group.items()}
    rows = []
    for arm in EXTENDED_ARMS:
        row_path = args.output / f'extended_{seed}_{arm}.json'
        if row_path.exists():
            rows.append(json.loads(row_path.read_text(encoding='utf-8')))
            continue
        model, cost = fit(arm, seed, training)
        result = {family: {split: evaluate(model, items) for split, items in per_split.items()}
                  for family, per_split in data.items()}
        row = {'seed': seed, 'arm': arm, 'training': cost, 'results': result}
        torch.save(model.state_dict(), args.output / f'extended_{seed}_{arm}.pt')
        save(row_path, row)
        rows.append(row)
        print(arm, ' '.join(f'{family}:{d["id"]["macro"]:.3f}/{d["depth"]["macro"]:.3f}'
                             for family, d in result.items()), flush=True)
    save(args.output / 'diagnostics.json', {'seed': seed, 'extended_updates': EXTENDED_STEPS, 'train_sha256': data_hashes,
         'source_sha256': hashes([Path(__file__)]), 'syntax_shortcuts': shortcuts, 'longer_fits': rows})


if __name__ == '__main__':
    main()
