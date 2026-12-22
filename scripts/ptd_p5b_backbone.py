"""CPU backbone qualification for P5-B, with paired data and frozen checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from ptd_p5a import fingerprint, save
from sakshi.reasoning.boolean import UNKNOWN, enumeration_labels, tensorize
from sakshi.reasoning.p5b_backbone import Reasoner
from sakshi.reasoning.p5b_data import cases


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1501, 1502, 1503)
KINDS = ('variable', 'neurosat')
SPLITS = ('one', 'short', 'long', 'resolution')
TRAIN_ROUNDS = 5
LONG_ROUNDS = 10


def chunks(items, batch):
    return [tensorize(items[start:start + batch]) for start in range(0, len(items), batch)]


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def fit(kind, seed, batches, rounds=(TRAIN_ROUNDS,), support_readout=False):
    torch.manual_seed(seed)
    model = Reasoner(kind, support_readout=support_readout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    started = time.perf_counter()
    for index, (premises, queries, labels) in enumerate(batches):
        logits = model(premises, queries, rounds[index % len(rounds)])
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), {'seconds': time.perf_counter() - started, 'last_loss': float(loss.detach()),
                          'parameters': sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def symmetry(model, batch, seed):
    from sakshi.reasoning.boolean import FIRST_VAR, VARIABLES

    premises, queries, _ = batch
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randperm(VARIABLES, generator=generator) + FIRST_VAR
    perm = torch.randperm(premises.shape[1], generator=generator)
    original = model(premises, queries, TRAIN_ROUNDS)
    renamed_premises = premises.clone()
    names = premises[..., [2, 4]]
    renamed_premises[..., [2, 4]] = torch.where(names >= FIRST_VAR, ids[(names - FIRST_VAR).clamp_min(0)], names)
    renamed_queries = queries.clone()
    renamed_queries[..., 1] = ids[queries[..., 1] - FIRST_VAR]
    mapped = model(renamed_premises[:, perm], renamed_queries, TRAIN_ROUNDS)
    return {'max_abs_logit_error': float((mapped - original).abs().max()),
            'prediction_agreement': float((mapped.argmax(-1) == original.argmax(-1)).float().mean())}


def scores(logits, targets):
    correct = logits.argmax(-1) == targets
    by_class = [float(correct[targets == i].float().mean()) for i in range(3)]
    return {'macro': statistics.mean(by_class), 'forced': statistics.mean(by_class[:2]),
            'unknown': by_class[UNKNOWN], 'class_accuracy': by_class}


@torch.no_grad()
def evaluate(model, batches, steps):
    labels, logits = [], []
    for premises, queries, targets in batches:
        labels.append(targets)
        logits.append(model(premises, queries, steps))
    return scores(torch.cat(logits), torch.cat(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5b')
    parser.add_argument('--steps', type=int, default=360)
    parser.add_argument('--eval-size', type=int, default=96)
    parser.add_argument('--round-jitter', action='store_true')
    parser.add_argument('--support-readout', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.eval_size < 1:
        parser.error('Use positive run sizes')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'backbone_manifest.json'
    paths = [Path(__file__), *(ROOT / 'src/sakshi/reasoning').glob('p5b_*.py'), ROOT / 'src/sakshi/reasoning/boolean.py']
    source_paths = [p for p in paths if p.name in ('ptd_p5b_backbone.py', 'p5b_data.py', 'p5b_backbone.py', 'boolean.py')]
    training_rounds = (5, 7, 9, 10) if args.round_jitter else (TRAIN_ROUNDS,)
    kinds = ('variable',) if args.support_readout else KINDS
    manifest = {'seeds': list(SEEDS), 'steps': args.steps, 'eval_size': args.eval_size, 'batch': 12,
                'tiny_steps': 120, 'rounds': TRAIN_ROUNDS, 'extended_rounds': LONG_ROUNDS,
                'training_rounds': list(training_rounds), 'kinds': list(kinds), 'support_readout': args.support_readout,
                'source_sha256': hashes(source_paths), 'torch': str(torch.__version__), 'cpu_threads': 1,
                'gate': {'tiny': .98, 'one': .90, 'short': .85, 'long_extended': .75, 'symmetry': 1.}}
    data = {}
    for seed in SEEDS:
        data[seed] = {split: cases(seed, split, n) for split, n in
                      [('tiny', 12), ('train', manifest['batch'] * args.steps), *((s, args.eval_size) for s in SPLITS)]}
    manifest['data_sha256'] = {str(seed): {s: fingerprint(items) for s, items in groups.items()}
                               for seed, groups in data.items()}
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        parser.error('Use a new output directory if the frozen source, data, or options change')
    save(manifest_path, manifest)
    audited = cases(1500, 'tiny', 40)
    if not all(enumeration_labels(p.clauses, p.queries) == p.labels for p in audited):
        raise RuntimeError('Labels disagree with independent enumeration')
    rows = []
    for seed, groups in data.items():
        batches = {split: chunks(items, 12) for split, items in groups.items()}
        for kind in kinds:
            path = args.output / f'backbone_{seed}_{kind}.json'
            ckpt = args.output / f'backbone_{seed}_{kind}.pt'
            if path.exists() and ckpt.exists():
                rows.append(json.loads(path.read_text(encoding='utf-8')))
                continue
            tiny, _ = fit(kind, seed, batches['tiny'] * manifest['tiny_steps'], support_readout=args.support_readout)
            model, training = fit(kind, seed, batches['train'], training_rounds, args.support_readout)
            metrics = {'tiny': evaluate(tiny, batches['tiny'], TRAIN_ROUNDS),
                       **{s: evaluate(model, batches[s], TRAIN_ROUNDS) for s in SPLITS},
                       'long_extended': evaluate(model, batches['long'], LONG_ROUNDS),
                       'resolution_extended': evaluate(model, batches['resolution'], LONG_ROUNDS)}
            row = {'seed': seed, 'kind': kind, 'training': training, 'scores': metrics,
                   'symmetry': symmetry(model, batches['long'][0], seed)}
            torch.save(model.state_dict(), ckpt)
            save(path, row)
            rows.append(row)
            print(f'{seed} {kind}: ' + ' '.join(f'{name}={scores["macro"]:.3f}' for name, scores in metrics.items()),
                  flush=True)
    gates = manifest['gate']
    verdict = all(r['scores'][name]['macro'] >= threshold for r in rows if r['kind'] == 'variable'
                  for name, threshold in gates.items() if name != 'symmetry')
    verdict = verdict and all(r['symmetry']['prediction_agreement'] >= gates['symmetry'] for r in rows)
    summary = {'rows': rows, 'tiny_reference_agreement': len(audited), 'qualified': verdict}
    save(args.output / 'backbone_summary.json', summary)
    print(f'Backbone qualification: {verdict}', flush=True)


if __name__ == '__main__':
    main()
