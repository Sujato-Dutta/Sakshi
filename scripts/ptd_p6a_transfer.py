"""Leave-one-family-out processor transfer with the same small target support sets."""

import argparse
import copy
import json
from pathlib import Path
import statistics

import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, hashes
from ptd_p6a import SEEDS, batches, evaluate, fit, training_batches
from sakshi.reasoning.p6a_data import FAMILIES, SPLITS, examples
from sakshi.reasoning.p6a_model import RelationalReasoner


TRANSFER_ARMS = ('continuous', 'phase')
TRANSFER_SEEDS = SEEDS[:2]
SETUPS = ('pretrained_frozen', 'random_frozen', 'scratch_trainable')
TARGET_ITEMS = 36
TARGET_STEPS = 60
SOURCE_STEPS = 90


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p6a/transfer')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    manifest = {'seeds': list(TRANSFER_SEEDS), 'arms': list(TRANSFER_ARMS), 'setups': list(SETUPS),
                'source_steps': SOURCE_STEPS, 'target_steps': TARGET_STEPS, 'target_items': TARGET_ITEMS,
                'source_sha256': hashes([Path(__file__), ROOT / 'scripts/ptd_p6a.py',
                                         *(ROOT / 'src/sakshi/reasoning').glob('p6a_*.py')])}
    if manifest_path.exists() and manifest != json.loads(manifest_path.read_text(encoding='utf-8')):
        parser.error('Use the original protocol or a fresh output directory')
    save(manifest_path, manifest)
    rows = []
    for seed in TRANSFER_SEEDS:
        for target in FAMILIES:
            allowed = tuple(family for family in FAMILIES if family != target)
            source, source_hash = training_batches(seed + 300, SOURCE_STEPS, allowed)
            support = examples(target, 'train', seed + 400, TARGET_ITEMS)
            support_batches = batches(support, 9)
            adaptation = [(target, support_batches[i % len(support_batches)]) for i in range(TARGET_STEPS)]
            held = {split: examples(target, split, seed + 500, 48) for split in SPLITS}
            for arm in TRANSFER_ARMS:
                row_path = args.output / f'{seed}_{target}_{arm}.json'
                if row_path.exists():
                    rows.append(json.loads(row_path.read_text(encoding='utf-8')))
                    continue
                torch.manual_seed(seed)
                original = RelationalReasoner(arm)
                pretrained, source_cost = fit(arm, seed, source, copy.deepcopy(original))
                row = {'seed': seed, 'target': target, 'arm': arm, 'source_families': list(allowed),
                       'source_sha256': source_hash, 'target_support_sha256': fingerprint(support),
                       'target_eval_sha256': {split: fingerprint(items) for split, items in held.items()},
                       'source_fit': source_cost, 'results': {}}
                # The target interface begins identically across the three arms.
                for setup in SETUPS:
                    model = copy.deepcopy(pretrained if setup == 'pretrained_frozen' else original)
                    model.interfaces.load_state_dict(original.interfaces.state_dict())
                    for family in FAMILIES:
                        model.interfaces[family].requires_grad_(family == target)
                    model.processor.requires_grad_(setup == 'scratch_trainable')
                    model, cost = fit(arm, seed, adaptation, model)
                    row['results'][setup] = {'fit': cost, **{split: evaluate(model, items) for split, items in held.items()}}
                    torch.save(model.state_dict(), args.output / f'{seed}_{target}_{arm}_{setup}.pt')
                save(row_path, row)
                rows.append(row)
                print(f'{seed} {target} {arm}: ' + ' '.join(f'{mode}={row["results"][mode]["depth"]["macro"]:.3f}'
                                                           for mode in SETUPS), flush=True)
    means = {arm: {target: {setup: {split: statistics.mean(r['results'][setup][split]['macro'] for r in rows
                                                           if r['target'] == target and r['arm'] == arm) for split in SPLITS}
                           for setup in SETUPS} for target in FAMILIES} for arm in TRANSFER_ARMS}
    save(args.output / 'summary.json', {'means': means, 'rows': rows})


if __name__ == '__main__':
    main()
