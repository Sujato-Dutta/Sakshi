"""CPU P5-C2 experiment with paired training and frozen reference controls."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, SEEDS, hashes, scores
from ptd_p5b_worlds import load_backbone
from ptd_p5c_frozen import BATCH, ROUNDS, branch_classes, conflict_measures, earliest
from sakshi.reasoning.boolean import FIRST_VAR, VARIABLES, tensorize
from sakshi.reasoning.p5b_backbone import Reasoner
from sakshi.reasoning.p5b_data import parse
from sakshi.reasoning.p5b_worlds import Worlds
from sakshi.reasoning.p5c_counterfactual import Counterfactual
from sakshi.reasoning.p5c_data import SPLITS, examples, implication_graph, reference, synchronous, conflict_keys


ARMS = ('classification', 'conflict_aux', 'single', 'tied', 'neurosat', 'clamped')
LEARNED = ARMS[:5]
COUNTERFACTUAL = ARMS[:3]
TRAIN_ROUNDS = {'classification': 6, 'conflict_aux': 6, 'single': 12, 'tied': 36, 'neurosat': 36}
UPDATE_ROUNDS = {'classification': ROUNDS, 'conflict_aux': ROUNDS, 'single': 2 * ROUNDS,
                 'tied': 6 * ROUNDS, 'neurosat': 6 * ROUNDS, 'clamped': ROUNDS}
TRAIN_BATCH = 8
CONFLICT_WEIGHT = .35


def model_for(arm, seed, backbones, worlds):
    if arm == 'clamped':
        model = Worlds(load_backbone(backbones, seed), 'clamped')
        model.load_state_dict(torch.load(worlds / f'world_{seed}_clamped.pt', weights_only=True))
        return model.eval().requires_grad_(False)
    if arm == 'neurosat':
        return Reasoner('neurosat')
    baseline = load_backbone(backbones, seed)
    if arm == 'tied':
        return baseline
    return Counterfactual(baseline.workspace, single=arm == 'single')


def forward(arm, model, premises, queries, rounds):
    if arm in COUNTERFACTUAL:
        logits, branch, _ = model(premises, queries, rounds)
        return logits, branch
    if arm == 'clamped':
        logits, _, _ = model(premises, queries, min(rounds, ROUNDS), rounds)
        return logits, None
    return model(premises, queries, rounds), None


def train(arm, model, batches):
    if arm not in LEARNED:
        return {'seconds': 0., 'loss': None, 'trainable_parameters': 0}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    started = time.perf_counter()
    ticks = TRAIN_ROUNDS[arm]
    for index, (premises, queries, target, conflicts) in enumerate(batches):
        # Controls also train at extended horizons to reduce train/test unroll mismatch.
        rounds = ticks if index % 3 else min(UPDATE_ROUNDS[arm], ticks * 2)
        logits, trace = forward(arm, model, premises, queries, rounds)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        if arm == 'conflict_aux':
            truth = conflicts[..., :rounds + 1, :].to(trace.dtype)
            loss = loss + CONFLICT_WEIGHT * F.binary_cross_entropy_with_logits(trace, truth)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return {'seconds': time.perf_counter() - started, 'loss': float(loss.detach()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


@torch.no_grad()
def profile(arm, model, inputs, rounds, repeats=11):
    for _ in range(2):
        forward(arm, model, *inputs[:2], rounds)
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        forward(arm, model, *inputs[:2], rounds)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def calibrate(arm, model, inputs, target):
    if arm in ('classification', 'conflict_aux'):
        steps = (ROUNDS,)
    elif arm == 'clamped':
        steps = (6, 8, 10, 12, 16, 20, 28)
    elif arm == 'single':
        steps = (8, 12, 16, 20, 24, 32, 40)
    else:
        steps = (8, 12, 16, 24, 36, 48, 64, 72)
    times = {step: profile(arm, model, inputs, step, 7) for step in steps}
    return min(times, key=lambda step: abs(times[step] - target)), times


@torch.no_grad()
def symmetry(arm, model, inputs, rounds, seed):
    premises, queries, _ = inputs
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(VARIABLES, generator=generator) + FIRST_VAR
    clause_order = torch.randperm(premises.shape[1], generator=generator)
    names = premises[..., [2, 4]]
    renamed = premises.clone()
    renamed[..., [2, 4]] = torch.where(names >= FIRST_VAR, permutation[(names - FIRST_VAR).clamp_min(0)], names)
    renamed_queries = queries.clone()
    renamed_queries[..., 1] = permutation[queries[..., 1] - FIRST_VAR]
    before, trace = forward(arm, model, premises, queries, rounds)
    after, replay = forward(arm, model, renamed[:, clause_order], renamed_queries, rounds)
    return {'class_agreement': float((before.argmax(-1) == after.argmax(-1)).float().mean()),
            'max_logit_error': float((before - after).abs().max()),
            'max_branch_logit_error': float((trace - replay).abs().max()) if trace is not None else None}


@torch.no_grad()
def evaluate(arm, model, items, rounds, references):
    depth, exact = references
    logits, labels, branch_times = [], [], []
    for start in range(0, len(items), BATCH):
        premises, queries, gold = tensorize(items[start:start + BATCH])
        prediction, trace = forward(arm, model, premises, queries, rounds)
        logits.append(prediction)
        labels.append(gold)
        if trace is not None:
            branch_times.append(earliest((trace > 0).transpose(-1, -2)))
    logits, labels = torch.cat(logits), torch.cat(labels)
    output = scores(logits, labels)
    proof = depth.amax(-1)
    correct = logits.argmax(-1) == labels
    output['forced_by_depth'] = {str(int(d)): {'correct': int(correct[proof == d].sum()), 'total': int((proof == d).sum())}
                                 for d in proof[proof >= 0].unique()}
    if branch_times:
        branch_times = torch.cat(branch_times)
        dimensions = branch_times.shape[-1]
        output['conflicts'] = conflict_measures(branch_times, exact[..., :dimensions], depth[..., :dimensions])
        output['first_conflict_per_query'] = branch_times.tolist()
        output['both_branches_rejected'] = int((branch_times >= 0).all(-1).sum()) if dimensions == 2 else None
    errors = (~correct).nonzero().tolist()[:3]
    output['failures'] = [{'tokens': items[i].tokens, 'query': items[i].queries[j], 'expected': int(labels[i, j]),
                           'prediction': int(logits[i, j].argmax()), 'depth': int(proof[i, j])} for i, j in errors]
    return output


def symbolic_latency(inputs):
    premises, queries, labels = inputs

    def probe():
        inc = parse(premises, queries)
        raw, masks, raw_queries = inc.literals.tolist(), inc.mask.tolist(), inc.query.tolist()

        def signed(index):
            return (index // 2 + 1) * (-1 if index & 1 else 1)

        outputs = []
        for clauses, mask, query_set in zip(raw, masks, raw_queries):
            graph = implication_graph([(signed(a), signed(b)) for (a, b), keep in zip(clauses, mask) if keep])
            row = []
            for query in map(signed, query_set):
                conflict = []
                for assumption in (query, -query):
                    reached = {assumption}
                    while True:
                        next_reached = reached.union(*(graph.get(lit, ()) for lit in reached))
                        if conflict_keys(next_reached) or next_reached == reached:
                            conflict.append(bool(conflict_keys(next_reached)))
                            break
                        reached = next_reached
                row.append(conflict)
            outputs.append(row)
        return branch_classes(torch.tensor(outputs))

    if not torch.equal(probe(), labels):
        raise RuntimeError('Offline symbolic control disagrees with raw labels')
    times = []
    for _ in range(17):
        begin = time.perf_counter_ns()
        probe()
        times.append((time.perf_counter_ns() - begin) / 1e6)
    return statistics.median(times)


def checkpoints_sha(backbones, worlds):
    paths = [path for seed in SEEDS for path in (backbones / f'backbone_{seed}_variable.pt',
                                                worlds / f'world_{seed}_clamped.pt')]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    parser.add_argument('--worlds', type=Path, default=ROOT / 'results/p5b/worlds')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/p5c/learned')
    parser.add_argument('--steps', type=int, default=180)
    parser.add_argument('--eval-size', type=int, default=96)
    args = parser.parse_args()
    if min(args.steps, args.eval_size) < 1:
        parser.error('Use positive run sizes')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'manifest.json'
    sources = [Path(__file__), ROOT / 'scripts/ptd_p5c_frozen.py', ROOT / 'scripts/ptd_p5b_worlds.py',
               ROOT / 'scripts/ptd_p5b_backbone.py', *(ROOT / 'src/sakshi/reasoning').glob('*.py')]
    data = {seed: {'train': examples(seed + 300, 'train', TRAIN_BATCH * args.steps),
                   **{split: examples(seed + 400, split, args.eval_size) for split in SPLITS}} for seed in SEEDS}
    manifest = {'seeds': list(SEEDS), 'arms': list(ARMS), 'steps': args.steps, 'eval_size': args.eval_size,
                'train_batch': TRAIN_BATCH, 'train_rounds': TRAIN_ROUNDS, 'operation_rounds': UPDATE_ROUNDS,
                'conflict_aux_weight': CONFLICT_WEIGHT, 'torch': str(torch.__version__), 'cpu_threads': 1,
                'source_sha256': hashes(sources), 'checkpoints_sha256': checkpoints_sha(args.backbones, args.worlds),
                'data_sha256': {str(seed): {k: fingerprint(v) for k, v in groups.items()} for seed, groups in data.items()}}
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        parser.error('Use a new output directory when frozen inputs change')
    save(path, manifest)
    rows, symbolic = [], {}
    for seed, groups in data.items():
        train_items = groups['train']
        training = []
        for start in range(0, len(train_items), TRAIN_BATCH):
            items = train_items[start:start + TRAIN_BATCH]
            supports, _, _ = reference(items, ROUNDS)
            events = supports.all(-1).any(-1).transpose(-1, -2)
            training.append((*tensorize(items), events))
        references = {}
        exact_rows = {}
        for split in SPLITS:
            _, depth, first = reference(groups[split], ROUNDS)
            references[split] = (depth, first)
            labels = torch.tensor([p.labels for p in groups[split]])
            exact_rows[split] = scores(F.one_hot(branch_classes(first >= 0), 3).float(), labels)
            if exact_rows[split]['macro'] != 1.:
                raise RuntimeError('Reference horizon insufficient on the generated evaluation set')
        calibration = tensorize(examples(seed + 500, 'long', BATCH))
        timing = tensorize(groups['long'][:BATCH])
        symbolic[str(seed)] = {'scores': exact_rows, 'latency_ms': symbolic_latency(timing)}
        for arm in ARMS:
            row_path = args.output / f'{seed}_{arm}.json'
            checkpoint = args.output / f'{seed}_{arm}.pt'
            if row_path.exists() and (checkpoint.exists() or arm == 'clamped'):
                row = json.loads(row_path.read_text(encoding='utf-8'))
                rows.append(row)
                if arm == 'classification':
                    target_latency = row['calibration_target_ms']
                continue
            torch.manual_seed(seed)
            model = model_for(arm, seed, args.backbones, args.worlds)
            cost = train(arm, model.train(arm != 'clamped'), training)
            model.eval()
            if arm == 'classification':
                target_latency = profile(arm, model, calibration, ROUNDS, 17)
            measured_rounds, times = calibrate(arm, model, calibration, target_latency)
            fixed_rounds = UPDATE_ROUNDS[arm]
            fixed = {split: evaluate(arm, model, groups[split], fixed_rounds, references[split]) for split in SPLITS}
            matched = fixed if measured_rounds == fixed_rounds else {
                split: evaluate(arm, model, groups[split], measured_rounds, references[split]) for split in SPLITS}
            row = {'seed': seed, 'arm': arm, 'training': cost, 'parameters': sum(p.numel() for p in model.parameters()),
                   'operation_rounds': fixed_rounds, 'calibrated_rounds': measured_rounds, 'calibration_ms': times,
                   'calibration_target_ms': target_latency,
                   'operation_latency_ms': profile(arm, model, timing, fixed_rounds),
                   'calibrated_latency_ms': profile(arm, model, timing, measured_rounds),
                   'operation': fixed, 'calibrated': matched, 'symmetry': symmetry(arm, model, timing, fixed_rounds, seed)}
            if arm != 'clamped':
                torch.save(model.state_dict(), checkpoint)
            save(row_path, row)
            rows.append(row)
            print(f'{seed} {arm}: ' + ' '.join(f'{split}={fixed[split]["macro"]:.3f}' for split in SPLITS), flush=True)
    aggregate_rows = {arm: {mode: {split: {key: statistics.mean(row[mode][split][key] for row in rows if row['arm'] == arm)
                                          for key in ('macro', 'forced', 'unknown')}
                                  for split in SPLITS} for mode in ('operation', 'calibrated')} for arm in ARMS}
    save(args.output / 'summary.json', {'rows': rows, 'symbolic': symbolic, 'means': aggregate_rows})


if __name__ == '__main__':
    main()
