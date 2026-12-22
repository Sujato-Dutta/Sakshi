"""CPU comparison of two-world mechanisms on qualified, frozen P5-B backbones."""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from ptd_p5a import fingerprint, peak_rss_mib, save
from ptd_p5b_backbone import ROOT, SEEDS, TRAIN_ROUNDS, LONG_ROUNDS, chunks, hashes, scores
from sakshi.reasoning.boolean import UNKNOWN, VARIABLES, sample, tensorize
from sakshi.reasoning.p5b_backbone import Reasoner
from sakshi.reasoning.p5b_data import cases
from sakshi.reasoning.p5b_worlds import (ARMS, COUPLING, PHASE, STEP_SIZE, WELL, Worlds, assignment_objective,
                                          clause_terms, disagreement, hard_spins)


SPLITS = ('short', 'long', 'resolution')
ROUNDS = 8
BATCH = 12
AUX = .7


def seed_noise(seed, index, labels):
    gen = torch.Generator().manual_seed(seed * 5003 + index)
    return torch.randn(labels.numel(), VARIABLES, generator=gen)


def make_training(seed, count):
    problems = cases(seed, 'world_train', count)
    rng = np.random.default_rng(np.random.SeedSequence([88305, seed]))
    for index in range(1, count, 3):
        problems[index] = sample(rng, int(rng.integers(2, 5)), 'connected' if index % 2 else 'chain')
    return problems


def load_backbone(directory, seed):
    model = Reasoner('variable', support_readout=True)
    model.load_state_dict(torch.load(directory / f'backbone_{seed}_variable.pt', weights_only=True))
    return model.eval()


def train(arm, backbone, seed, batches):
    torch.manual_seed(seed)
    model = Worlds(backbone, arm)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.003)
    loss_weight = 0. if arm == 'coupled_class_only' else AUX
    started = time.perf_counter()
    for index, (premises, queries, labels) in enumerate(batches):
        noise = seed_noise(seed, index, labels) if arm == 'random' else None
        logits, worlds, info = model(premises, queries, TRAIN_ROUNDS, ROUNDS, noise=noise)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        if loss_weight:
            loss = loss + loss_weight * assignment_objective(worlds, info['formula'], info['indicator'], labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), {'seconds': time.perf_counter() - started, 'last_loss': float(loss.detach()),
                          'total_params': sum(p.numel() for p in model.parameters()),
                          'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad)}


@torch.no_grad()
def evaluate(model, items, prefix, rounds, seed, *, coupling=None):
    all_labels, all_logits, all_extra = [], [], {}
    failures = []
    for index, (p, q, labels) in enumerate(chunks(items, BATCH)):
        noise = seed_noise(seed, 8000 + index, labels) if model.arm == 'random' else None
        logits, worlds, info = model(p, q, prefix, rounds, noise=noise, diagnostics=True, coupling=coupling)
        spins = hard_spins(worlds)
        violations, _, _ = clause_terms(info['formula'], spins)
        satisfied = violations.sum(-1) == 0
        different = disagreement(spins, info['indicator']).bool()
        recovery = satisfied.all(-1) & different
        unknown = labels.flatten() == UNKNOWN
        forced = ~unknown
        deltas = info['energies'].diff(dim=0)
        extra = {'valid_opposite_unknown': recovery[unknown].float(), 'opposite_unknown': different[unknown].float(),
                 'valid_world_fraction': satisfied.float().mean(-1),
                 'fraction_with_two_valid_worlds': satisfied.all(-1).float(),
                 'false_opposite_forced': recovery[forced].float(),
                 'opposite_forced': different[forced].float(),
                 'energy_reduction': info['energies'][0] - info['energies'][-1],
                 'fraction_monotone_energy': (deltas <= 1e-6).all(dim=0).float(),
                 'final_max_update': info['residuals'][-1],
                 'converged': (info['residuals'][-1] < 1e-3).float(), 'phase_open': info['route_open']}
        for name, values in extra.items():
            all_extra.setdefault(name, []).append(values)
        if len(failures) < 3:
            failed = (logits.argmax(-1).flatten() != labels.flatten()) | (unknown & ~recovery)
            for entry in failed.nonzero().flatten().tolist()[:3 - len(failures)]:
                row, column = divmod(entry, labels.shape[1])
                problem = items[index * BATCH + row]
                failures.append({'tokens': problem.tokens, 'query': problem.queries[column],
                                 'label': int(labels[row, column]), 'prediction': int(logits[row, column].argmax()),
                                 'hard_violations_per_world': violations[entry].sum(-1).int().tolist(),
                                 'opposite': bool(different[entry]), 'proof_depth': problem.proof_depth})
        all_labels.append(labels)
        all_logits.append(logits)
    return {**scores(torch.cat(all_logits), torch.cat(all_labels)),
            **{name: float(torch.cat(values).mean()) for name, values in all_extra.items()}, 'failures': failures}


@torch.no_grad()
def profile(model, inputs, rounds, trials=17):
    premises, queries, labels = inputs
    noise = seed_noise(1511, 0, labels) if model.arm == 'random' else None
    for _ in range(3):
        model(premises, queries, LONG_ROUNDS, rounds, noise=noise)
    timings = []
    for _ in range(trials):
        start = time.perf_counter_ns()
        model(premises, queries, LONG_ROUNDS, rounds, noise=noise)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(timings)


def calibrate(backbones):
    """Select alternative inference horizons with a development-only timing probe."""
    probe = tensorize(cases(1510, 'long', BATCH))
    baseline = Worlds(load_backbone(backbones, SEEDS[0]), 'p5a').eval()
    target = profile(baseline, probe, ROUNDS, 21)
    chosen = {'p5a': ROUNDS}
    history = {'p5a': {str(ROUNDS): target}}
    for arm in ARMS:
        if arm == 'p5a':
            continue
        model = Worlds(load_backbone(backbones, SEEDS[0]), arm).eval()
        costs = {horizon: profile(model, probe, horizon, 13) for horizon in (ROUNDS, 12, 16, 24, 36, 52)}
        chosen[arm] = min(costs, key=lambda horizon: abs(costs[horizon] - target))
        history[arm] = {str(horizon): value for horizon, value in costs.items()}
    return chosen, history


@torch.no_grad()
def binding_check(backbone, items, seed):
    """Relabel each clause independently to interrupt repeated-variable binding."""
    generator = torch.Generator().manual_seed(seed)
    results, labels = [], []
    for premises, queries, targets in chunks(items, BATCH):
        from sakshi.reasoning.boolean import FIRST_VAR

        names = premises[..., [2, 4]]
        order = torch.rand(len(premises), premises.shape[1], VARIABLES, generator=generator).argsort(-1)
        remap = order.gather(-1, (names - FIRST_VAR).clamp_min(0)) + FIRST_VAR
        scrambled = premises.clone()
        scrambled[..., [2, 4]] = torch.where(names >= FIRST_VAR, remap, names)
        results.append(backbone(scrambled, queries, TRAIN_ROUNDS))
        labels.append(targets)
    return scores(torch.cat(results), torch.cat(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5b/worlds')
    parser.add_argument('--steps', type=int, default=240)
    parser.add_argument('--eval-size', type=int, default=96)
    args = parser.parse_args()
    if min(args.steps, args.eval_size) < 1:
        parser.error('Use positive run sizes')
    torch.set_num_threads(1)
    qualification = json.loads((args.backbones / 'backbone_summary.json').read_text(encoding='utf-8'))
    if not qualification['qualified']:
        parser.error('Qualify the variable workspace before running world comparisons')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'world_manifest.json'
    paths = [Path(__file__), ROOT / 'scripts/ptd_p5b_backbone.py', ROOT / 'scripts/ptd_p5a.py',
             *(ROOT / 'src/sakshi/reasoning').glob('*.py')]
    source_hashes = hashes(paths)
    trained_backbones = {str(seed): (args.backbones / f'backbone_{seed}_variable.pt').resolve() for seed in SEEDS}
    import hashlib
    checkpoint_hashes = {seed: hashlib.sha256(path.read_bytes()).hexdigest() for seed, path in trained_backbones.items()}
    training = {seed: make_training(seed, BATCH * args.steps) for seed in SEEDS}
    evaluation = {seed: {s: cases(seed + 100, s, args.eval_size) for s in SPLITS} for seed in SEEDS}
    protocol = {'seeds': list(SEEDS), 'arms': list(ARMS), 'steps': args.steps, 'eval_size': args.eval_size,
                'batch': BATCH, 'world_rounds': ROUNDS, 'prefix_rounds': TRAIN_ROUNDS,
                'long_prefix_rounds': LONG_ROUNDS, 'coupling': COUPLING, 'step_size': STEP_SIZE, 'well': WELL,
                'phase_router': PHASE, 'auxiliary_weight': AUX, 'torch': str(torch.__version__), 'cpu_threads': 1,
                'source_sha256': source_hashes, 'backbone_sha256': checkpoint_hashes,
                'train_sha256': {str(seed): fingerprint(items) for seed, items in training.items()},
                'eval_sha256': {str(seed): {s: fingerprint(items) for s, items in splits.items()}
                                for seed, splits in evaluation.items()}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if protocol != manifest['protocol']:
            parser.error('Frozen inputs or source changed. Use a new output directory.')
        horizons = manifest['calibrated_rounds']
    else:
        horizons, timing = calibrate(args.backbones)
        save(manifest_path, {'protocol': protocol, 'calibrated_rounds': horizons, 'timing_probe_ms': timing})
    rows = []
    binding = {}
    for seed in SEEDS:
        batches = chunks(training[seed], BATCH)
        binding[str(seed)] = binding_check(load_backbone(args.backbones, seed), evaluation[seed]['short'], seed)
        for arm in ARMS:
            path = args.output / f'world_{seed}_{arm}.json'
            ckpt = args.output / f'world_{seed}_{arm}.pt'
            if path.exists() and ckpt.exists():
                rows.append(json.loads(path.read_text(encoding='utf-8')))
                continue
            model, cost = train(arm, load_backbone(args.backbones, seed), seed, batches)
            timing_inputs = tensorize(evaluation[seed]['long'][:BATCH])
            result = {'seed': seed, 'arm': arm, 'training': cost,
                      'inference_ms': profile(model, timing_inputs, ROUNDS), 'operation_scores': {},
                      'calibrated_ms': profile(model, timing_inputs, horizons[arm]), 'calibrated_scores': {}}
            for split, items in evaluation[seed].items():
                prefix = TRAIN_ROUNDS if split == 'short' else LONG_ROUNDS
                measured = evaluate(model, items, prefix, ROUNDS, seed)
                result['operation_scores'][split] = measured
                result['calibrated_scores'][split] = (measured if horizons[arm] == ROUNDS else
                                                       evaluate(model, items, prefix, horizons[arm], seed))
            if arm == 'coupled':
                result['coupling_replay'] = {str(lam): evaluate(model, evaluation[seed]['resolution'], LONG_ROUNDS,
                                                               ROUNDS, seed, coupling=lam)
                                             for lam in (0., 2 * COUPLING)}
            result['process_peak_rss_mib'] = peak_rss_mib()
            torch.save(model.state_dict(), ckpt)
            save(path, result)
            rows.append(result)
            readable = result['operation_scores']['resolution']
            print(f'{seed} {arm} resolution macro={readable["macro"]:.3f} '
                  f'valid-pair={readable["valid_opposite_unknown"]:.3f} '
                  f'forced={readable["forced"]:.3f} CPU={result["inference_ms"]:.2f}ms', flush=True)

    fields = ('macro', 'forced', 'valid_opposite_unknown', 'opposite_unknown', 'valid_world_fraction',
              'false_opposite_forced', 'final_max_update', 'converged', 'fraction_monotone_energy', 'phase_open')
    means = {}
    for arm in ARMS:
        matching = [row for row in rows if row['arm'] == arm]
        means[arm] = {mode: {split: {key: statistics.mean(r[mode][split][key] for r in matching) for key in fields}
                            for split in SPLITS} for mode in ('operation_scores', 'calibrated_scores')}
        means[arm].update({field: statistics.median(r[field] for r in matching) for field in
                           ('inference_ms', 'calibrated_ms', 'process_peak_rss_mib')})
    save(args.output / 'world_summary.json', {'rows': rows, 'means': means, 'binding_intervention': binding})


if __name__ == '__main__':
    main()
