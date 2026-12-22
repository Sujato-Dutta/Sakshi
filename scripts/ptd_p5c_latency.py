"""CPU latency replay with per-checkpoint budgets selected on an independent probe."""

import argparse
import json
from pathlib import Path
import statistics

import torch

from ptd_p5a import save
from ptd_p5b_backbone import ROOT, SEEDS, hashes
from ptd_p5c_clamp import ClampReadout, score
from ptd_p5c_frozen import BATCH, ROUNDS
from ptd_p5c_learned import ARMS, evaluate, model_for, profile
from sakshi.reasoning.boolean import tensorize
from sakshi.reasoning.p5c_data import examples, reference


def latency_horizon(arm, model, calibration, target, start):
    if arm in ('classification', 'conflict_aux'):
        return ROUNDS
    measured = {}
    for candidate in (max(4, start // 2), start, 2 * start):
        measured[candidate] = profile(arm, model, calibration, candidate, 5)
    lower, upper = sorted(measured)[::2]
    slope = (measured[upper] - measured[lower]) / (upper - lower)
    if slope > 0:
        estimate = min(192, max(4, round(start + (target - measured[start]) / slope)))
        for candidate in {estimate, max(4, estimate - 3), min(192, estimate + 3)} - measured.keys():
            measured[candidate] = profile(arm, model, calibration, candidate, 7)
    return min(measured, key=lambda rounds: abs(measured[rounds] - target))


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
        calibration = tensorize(examples(seed + 700, 'long', BATCH))
        items = examples(seed + 400, 'long', protocol['eval_size'])
        test = tensorize(items[:BATCH])
        _, depth, first = reference(items, ROUNDS)
        for arm in ('conflict_aux', *(arm for arm in ARMS if arm != 'conflict_aux'), 'clamp_readout'):
            if arm == 'clamp_readout':
                model = ClampReadout(model_for('clamped', seed, args.backbones, args.worlds)).eval()
                model.readout.load_state_dict(torch.load(args.learned / f'{seed}_{arm}.pt', weights_only=True))
                start = json.loads((args.learned / f'{seed}_{arm}.json').read_text(encoding='utf-8'))['calibrated_horizon']
            else:
                model = model_for(arm, seed, args.backbones, args.worlds).eval()
                if arm != 'clamped':
                    model.load_state_dict(torch.load(args.learned / f'{seed}_{arm}.pt', weights_only=True))
                start = json.loads((args.learned / f'{seed}_{arm}.json').read_text(encoding='utf-8'))['calibrated_rounds']
            if arm == 'conflict_aux':
                target = profile(arm, model, calibration, ROUNDS, 17)
            rounds = latency_horizon(arm, model, calibration, target, start)
            elapsed = profile(arm, model, test, rounds, 17)
            measured = score(model, items, rounds) if arm == 'clamp_readout' else evaluate(arm, model, items, rounds, (depth, first))
            rows.append({'seed': seed, 'arm': arm, 'rounds': rounds, 'latency_ms': elapsed,
                         'calibration_target_ms': target, 'long_scores': measured})
            print(f'{seed} {arm} {rounds} rounds, {elapsed:.2f} ms, macro={measured["macro"]:.3f}', flush=True)
    means = {arm: {'median_latency_ms': statistics.median(r['latency_ms'] for r in rows if r['arm'] == arm),
                   'long_macro': statistics.mean(r['long_scores']['macro'] for r in rows if r['arm'] == arm)}
             for arm in (*ARMS, 'clamp_readout')}
    save(args.learned / 'latency_replay.json', {'source_sha256': hashes([Path(__file__)]), 'rows': rows, 'means': means})


if __name__ == '__main__':
    main()
