"""Fit a capacity-matched readout while holding the P5-B clamped search frozen."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, SEEDS, hashes, scores
from ptd_p5c_frozen import BATCH
from ptd_p5c_learned import TRAIN_BATCH, model_for, profile
from sakshi.reasoning.boolean import tensorize
from sakshi.reasoning.p5b_data import parse
from sakshi.reasoning.p5b_worlds import clause_terms, hard_spins
from sakshi.reasoning.p5c_data import SPLITS, examples


PREFIX = 6
TRAIN_WORLD_ROUNDS = 7
OPERATION_WORLD_ROUNDS = 11


class ClampReadout(nn.Module):
    def __init__(self, search):
        super().__init__()
        self.search = search.eval().requires_grad_(False)
        self.readout = nn.Sequential(nn.Linear(15, 42), nn.SiLU(), nn.Linear(42, 42), nn.SiLU(), nn.Linear(42, 3))

    def features(self, premises, queries, rounds):
        with torch.no_grad():
            previous, worlds, details = self.search(premises, queries, PREFIX, rounds)
            formula = details['formula']
            query_sign = 1 - 2 * (parse(premises, queries).query.flatten() % 2)
            query = (worlds * details['indicator'][:, None]).sum(-1) * query_sign[:, None]
            soft, _, _ = clause_terms(formula, worlds)
            hard, _, _ = clause_terms(formula, hard_spins(worlds))
            count = formula.mask.sum(-1).clamp_min(1)[:, None]
            slot = torch.stack((query, soft.sum(-1) / count, soft.amax(-1), hard.sum(-1) / count,
                                (worlds.abs() >= .99).float().mean(-1), worlds.abs().mean(-1)), -1)
            ordering = query.argsort(-1, descending=True)
            ordered = slot.gather(1, ordering[..., None].expand_as(slot)).flatten(1)
            return torch.cat((previous.flatten(0, 1), ordered), -1).reshape(*previous.shape[:2], -1)

    def forward(self, premises, queries, rounds):
        return self.readout(self.features(premises, queries, rounds))


@torch.no_grad()
def score(model, items, rounds):
    logits, targets, proof_depths = [], [], []
    for start in range(0, len(items), BATCH):
        group = items[start:start + BATCH]
        premises, queries, labels = tensorize(group)
        logits.append(model(premises, queries, rounds))
        targets.append(labels)
        proof_depths.extend(item.proof_depth for item in group)
    logits, targets = torch.cat(logits), torch.cat(targets)
    depth = torch.tensor(proof_depths)[:, None].expand_as(targets)
    correct = logits.argmax(-1) == targets
    result = scores(logits, targets)
    result['forced_by_depth'] = {}
    for value in torch.unique(depth).tolist():
        forced = (depth == value) & (targets != 2)
        result['forced_by_depth'][str(value)] = {'correct': int(correct[forced].sum()), 'total': int(forced.sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learned', type=Path, default=ROOT / 'results/p5c/learned')
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    parser.add_argument('--worlds', type=Path, default=ROOT / 'results/p5b/worlds')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.learned / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ClampReadout(model_for('clamped', seed, args.backbones, args.worlds))
        optimizer = torch.optim.AdamW(model.readout.parameters(), lr=.003)
        items = examples(seed + 300, 'train', TRAIN_BATCH * protocol['steps'])
        if fingerprint(items) != protocol['data_sha256'][str(seed)]['train']:
            raise RuntimeError('Clamp inputs differ from the primary training manifest')
        started = time.perf_counter()
        for start in range(0, len(items), TRAIN_BATCH):
            premises, queries, labels = tensorize(items[start:start + TRAIN_BATCH])
            logits = model(premises, queries, TRAIN_WORLD_ROUNDS)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - started
        model.eval()
        target_config = json.loads((args.learned / f'{seed}_classification.json').read_text(encoding='utf-8'))
        target_latency = target_config['calibration_target_ms']
        probe = tensorize(examples(seed + 500, 'long', BATCH))
        calibration = {n: profile('clamp_readout', model, probe, n, 7) for n in (7, 11, 15, 21, 30, 42)}
        horizon = min(calibration, key=lambda n: abs(calibration[n] - target_latency))
        groups = {split: examples(seed + 400, split, protocol['eval_size']) for split in SPLITS}
        if {split: fingerprint(group) for split, group in groups.items()} != {
            key: protocol['data_sha256'][str(seed)][key] for key in SPLITS
        }:
            raise RuntimeError('Clamp evaluation differs from the primary evaluation manifest')
        outputs = {split: score(model, items, OPERATION_WORLD_ROUNDS) for split, items in groups.items()}
        calibrated = outputs if horizon == OPERATION_WORLD_ROUNDS else {
            split: score(model, items, horizon) for split, items in groups.items()}
        test_probe = tensorize(groups['long'][:BATCH])
        row = {'seed': seed, 'train_seconds': elapsed, 'trainable_parameters': sum(p.numel() for p in model.readout.parameters()),
               'operation': outputs, 'calibrated': calibrated, 'calibrated_horizon': horizon, 'calibration_ms': calibration,
               'operation_latency_ms': profile('clamp_readout', model, test_probe, OPERATION_WORLD_ROUNDS),
               'calibrated_latency_ms': profile('clamp_readout', model, test_probe, horizon)}
        torch.save(model.readout.state_dict(), args.learned / f'{seed}_clamp_readout.pt')
        save(args.learned / f'{seed}_clamp_readout.json', row)
        rows.append(row)
        print(f'{seed} matched clamp: long={outputs["long"]["macro"]:.3f} '
              f'resolution={outputs["resolution"]["macro"]:.3f}', flush=True)
    means = {mode: {split: {metric: statistics.mean(r[mode][split][metric] for r in rows)
                           for metric in ('macro', 'forced', 'unknown')} for split in SPLITS}
             for mode in ('operation', 'calibrated')}
    save(args.learned / 'clamp_readout_summary.json', {'source_sha256': hashes([Path(__file__)]),
         'prefix': PREFIX, 'train_world_rounds': TRAIN_WORLD_ROUNDS, 'operation_world_rounds': OPERATION_WORLD_ROUNDS,
         'rows': rows, 'means': means})


if __name__ == '__main__':
    main()
