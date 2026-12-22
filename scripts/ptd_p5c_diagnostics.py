"""Replay P5-C checkpoints to separate readout accuracy from first-conflict timing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import ROOT, SEEDS, hashes
from ptd_p5c_frozen import BATCH, ROUNDS
from ptd_p5c_learned import evaluate, model_for
from sakshi.reasoning.boolean import ENTAILED, UNKNOWN, reference_label, tensorize
from sakshi.reasoning.p5b_data import parse
from sakshi.reasoning.p5c_counterfactual import fork, propagate
from sakshi.reasoning.p5c_data import SPLITS, examples, make_problem, reference


def planted_cases(seed, count):
    """Exploratory held-out structural stress test with planted satisfiability."""
    rng = np.random.default_rng(np.random.SeedSequence([712032, seed]))
    result = []
    for _ in range(20 * count):
        size = int(rng.integers(10, 20))
        planted = rng.choice((-1, 1), size=size + 1)
        clauses = []
        for _ in range(2 * size):
            a, b = rng.choice(np.arange(1, size + 1), 2, replace=False)
            signs = rng.choice((-1, 1), 2)
            if signs[0] != planted[a] and signs[1] != planted[b]:
                signs[int(rng.integers(2))] *= -1
            clauses.append((int(signs[0] * a), int(signs[1] * b)))
        literals = [int(planted[i] * i) for i in range(1, size + 1)]
        labels = [reference_label(clauses, q) for q in literals]
        forced = [q for q, label in zip(literals, labels) if label == ENTAILED]
        free = [q for q, label in zip(literals, labels) if label == UNKNOWN]
        if forced and free:
            q = int(rng.choice(forced))
            other = int(rng.choice(free) * rng.choice((-1, 1)))
            result.append(make_problem(rng, clauses, (q, -q, other), 'planted_random'))
            if len(result) == count:
                return result
    raise RuntimeError('Could not generate the requested balanced planted cases')


@torch.no_grad()
def replay(model, items):
    exact, depth, first = reference(items, ROUNDS)
    expected = exact.all(-1).any(-1)
    branch_events, local_events, ablated = [], [], []
    for start in range(0, len(items), BATCH):
        p, q, _ = tensorize(items[start:start + BATCH])
        _, branch, local = model(p, q, ROUNDS)
        branch_events.append(branch.transpose(-1, -2) > 0)
        local_events.append(local > 0)
        incidence, shape = fork(parse(p, q))
        trace = propagate(model.workspace, incidence, ROUNDS).reshape(*shape, ROUNDS + 1, -1, 2,
                                                                      model.workspace.width + 1)
        left, right = trace.unbind(-2)
        features = torch.cat((torch.minimum(left, right), torch.maximum(left, right)), -1)
        features[..., :model.workspace.width] = 0
        features[..., model.workspace.width + 1:-1] = 0
        ablated.append(model.local(features).squeeze(-1).amax(-1) > 0)
    logits_positive = torch.cat(branch_events)
    variable_positive = torch.cat(local_events)
    support_only = torch.cat(ablated)
    final = logits_positive[..., -1]
    truth = expected[..., -1]
    early = logits_positive & ~expected
    local_truth = exact.all(-1)
    per_round = [{'false': int(early[..., t].sum()), 'missed': int((expected[..., t] & ~logits_positive[..., t]).sum()),
                  'expected': int(expected[..., t].sum())} for t in range(ROUNDS + 1)]
    ambiguous = (depth < 0).all(-1)
    return {'true_conflicts': int(truth.sum()), 'consistent_assumptions': int((~truth).sum()),
            'final_false': int((final & ~truth).sum()), 'final_missed': int((truth & ~final).sum()),
            'transient_false': int((early.any(-1) & ~truth & ~final).sum()),
            'support_only_final_false': int((support_only[..., -1] & ~truth).sum()),
            'support_only_final_missed': int((truth & ~support_only[..., -1]).sum()),
            'support_only_divergence_at_final': int((support_only[..., -1] != final).sum()),
            'local_true_hits': int((variable_positive & local_truth).sum()),
            'local_false_hits': int((variable_positive & ~local_truth).sum()),
            'local_expected_hits': int(local_truth.sum()), 'local_nonconflicting_slots': int((~local_truth).sum()),
            'undecided_both_consistent_at_final': int((ambiguous & ~final.any(-1)).sum()),
            'undecided_queries': int(ambiguous.sum()), 'conflict_rounds': per_round,
            'illustration': next(({'tokens': item.tokens, 'queries': item.queries, 'depth': depth[i].tolist(),
                                   'reference_first': first[i].tolist(), 'learner_events': logits_positive[i].tolist()}
                                  for i, item in enumerate(items) if early[i].any()), None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learned', type=Path, default=ROOT / 'results/p5c/learned')
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.learned / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for seed in SEEDS:
        planted = planted_cases(seed + 600, 64)
        _, planted_depths, planted_first = reference(planted, ROUNDS)
        for arm in ('classification', 'conflict_aux'):
            model = model_for(arm, seed, args.backbones, None).eval()
            model.load_state_dict(torch.load(args.learned / f'{seed}_{arm}.pt', weights_only=True))
            splits = {}
            for split in SPLITS:
                items = examples(seed + 400, split, protocol['eval_size'])
                if fingerprint(items) != protocol['data_sha256'][str(seed)][split]:
                    raise RuntimeError('Held-out replay does not match the learned training run')
                splits[split] = replay(model, items)
            rows.append({'seed': seed, 'arm': arm, 'splits': splits,
                         'planted_fingerprint': fingerprint(planted),
                         'planted_reference_censored': int(((planted_depths >= 0) & (planted_first < 0)).sum()),
                         'planted_scores': evaluate(arm, model, planted, ROUNDS, (planted_depths, planted_first))})
    save(args.learned / 'mechanism_replay.json', {'source_sha256': hashes([Path(__file__)]), 'rows': rows})


if __name__ == '__main__':
    main()
