"""Offline discrete checks and frozen-checkpoint stability diagnostics for P5-B."""

import argparse
import itertools
import json
from pathlib import Path
import statistics

import torch

from ptd_p5a import fingerprint, save
from ptd_p5b_backbone import LONG_ROUNDS, ROOT, SEEDS, chunks, evaluate as evaluate_backbone, hashes
from ptd_p5b_worlds import BATCH, ROUNDS, SPLITS, load_backbone, profile
from sakshi.reasoning.boolean import UNKNOWN, VARIABLES, tensorize
from sakshi.reasoning.p5b_data import cases, parse
from sakshi.reasoning.p5b_worlds import (ARMS, COUPLING, STEP_SIZE, WELL, Worlds, clause_terms,
                                          energy_and_gradient, formula_from_incidence, hard_spins)


def enumerate_thresholds():
    checks = 0
    for problem in cases(1701, 'tiny', 36):
        variables = sorted({abs(lit) for clause in problem.clauses for lit in clause})
        for query in problem.queries:
            costs = [[], []]
            for values in itertools.product((False, True), repeat=len(variables)):
                assignment = dict(zip(variables, values))

                def truth(literal):
                    return assignment[abs(literal)] == (literal > 0)

                costs[int(truth(query))].append(sum(not truth(a) and not truth(b) for a, b in problem.clauses))
            e0, e1 = map(min, costs)
            threshold = abs(e1 - e0)
            for strength in {0., max(0., threshold - .25), float(threshold), threshold + .25}:
                # Independent enumeration of pair energies after deduplicating identical costs per class.
                pairs = [(penalty_a + penalty_b - strength * (a != b), a != b)
                         for a in (0, 1) for b in (0, 1)
                         for penalty_a in set(costs[a]) for penalty_b in set(costs[b])]
                minimum = min(energy for energy, _ in pairs)
                possible = {opposite for energy, opposite in pairs if energy == minimum}
                expected = {False} if strength < threshold else {True} if strength > threshold else {False, True}
                if possible != expected:
                    raise RuntimeError('Enumerated pair ranking contradicts the discrete threshold')
                checks += 1
    return {'formulas': 36, 'queries': 108, 'energy_comparisons': checks}


@torch.no_grad()
def local_stability(model, items, strength):
    # Follow the exactly symmetric branch. Near projection boundaries we abstain
    # instead of assigning a Jacobian at a kink.
    premises, queries, labels = tensorize(items)
    incidence = parse(premises, queries)
    formula = formula_from_incidence(incidence)
    state = model.backbone.workspace(incidence, LONG_ROUNDS).reshape(len(items), VARIABLES, -1)
    features = state.repeat_interleave(queries.shape[1], 0)
    center = model.initial(features).tanh().mean(-1)
    unary = .12 * model.unary(features).tanh().transpose(1, 2)
    variables = incidence.query.flatten() // 2
    indicator = torch.nn.functional.one_hot(variables, VARIABLES).to(center.dtype)

    def iterate(z):
        _, gradient = energy_and_gradient(formula, z, unary, indicator, strength)
        trial = z - STEP_SIZE * gradient
        return trial.clamp(-1, 1), trial

    symmetric = center[:, None].expand(-1, 2, -1).clone()
    for _ in range(512):
        symmetric, _ = iterate(symmetric)
    advanced, raw = iterate(symmetric)
    drift = (advanced - symmetric).abs().amax(dim=(1, 2))
    at_kink = (raw[:, 0].abs() - 1).abs().amin(-1) < 1e-5
    radii, active_query, eligible = [], [], []
    for i, variable in enumerate(variables.tolist()):
        if drift[i] > 1e-5 or at_kink[i]:
            continue
        eligible.append(i)
        free = raw[i, 0].abs() < 1.
        active_query.append(bool(free[variable]))
        if free.any():
            hessian = torch.diag(WELL * (3 * symmetric[i, 0].double().square() - 1))
            selected = formula.mask[i] & ~formula.unit[i]
            endpoints = formula.variables[i, selected]
            cross = formula.signs[i, selected].prod(-1).double() / 4
            for (a, b), cross_term in zip(endpoints.tolist(), cross):
                hessian[a, b] += cross_term
                hessian[b, a] += cross_term
            hessian[variable, variable] -= strength / 2
            spectrum = torch.linalg.eigvalsh(hessian[free][:, free])
            radii.append(float((1 - STEP_SIZE * spectrum).abs().max()))
        else:
            radii.append(0.)
    perturb = indicator[:, None] * torch.tensor((1e-3, -1e-3))[None, :, None]
    displaced = (symmetric + perturb).clamp(-1, 1)
    for _ in range(96):
        displaced, _ = iterate(displaced)
    final_gap = ((displaced[:, 0] - displaced[:, 1]) * indicator).sum(-1).abs()
    opposite = ((displaced * indicator[:, None]).sum(-1) >= 0).sum(-1) == 1
    violated, _, _ = clause_terms(formula, hard_spins(displaced))
    valid = opposite & (violated.sum(-1) == 0).all(-1)
    unknown = labels.flatten() == UNKNOWN
    return {'queries': labels.numel(), 'eligible_fixed_points': len(eligible), 'free_query': sum(active_query),
            'unstable_antisymmetric': sum(radius > 1.0001 for radius in radii),
            'opposite_after_perturbation': int(opposite.sum()), 'valid_opposite_unknown': int((valid & unknown).sum()),
            'opposite_unknown': int((opposite & unknown).sum()), 'unknown_queries': int(unknown.sum()),
            'mean_final_query_gap': float(final_gap.mean()), 'max_fixed_point_drift': float(drift.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbones', type=Path, default=ROOT / 'results/p5b/support')
    parser.add_argument('--worlds', type=Path, default=ROOT / 'results/p5b/worlds')
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = args.worlds / 'world_manifest.json'
    experiment = json.loads(path.read_text(encoding='utf-8'))
    manifest = experiment['protocol']
    rows = []
    for seed in SEEDS:
        model = Worlds(load_backbone(args.backbones, seed), 'coupled').eval()
        model.load_state_dict(torch.load(args.worlds / f'world_{seed}_coupled.pt', weights_only=True))
        split_items = {split: cases(seed + 100, split, manifest['eval_size']) for split in SPLITS}
        if {s: fingerprint(items) for s, items in split_items.items()} != manifest['eval_sha256'][str(seed)]:
            raise RuntimeError('Diagnostic inputs differ from the frozen evaluation manifest')
        baseline = {split: {str(rounds): evaluate_backbone(model.backbone, chunks(items, BATCH), rounds)
                            for rounds in (5, LONG_ROUNDS, LONG_ROUNDS + 2 * ROUNDS)}
                    for split, items in split_items.items()}
        stability = {str(level): local_stability(model, split_items['resolution'][:16], level)
                     for level in (0., COUPLING, 2 * COUPLING)}
        probe = tensorize(split_items['long'][:BATCH])
        profile_rows = {}
        for arm in ARMS:
            reference = Worlds(load_backbone(args.backbones, seed), arm).eval()
            reference.load_state_dict(torch.load(args.worlds / f'world_{seed}_{arm}.pt', weights_only=True))
            timing_rounds = experiment['calibrated_rounds'][arm]
            step_matched = profile(reference, probe, ROUNDS, trials=17)
            replay = step_matched if timing_rounds == ROUNDS else profile(reference, probe, timing_rounds, trials=17)
            profile_rows[arm] = {'step_matched_ms': step_matched, 'calibrated_ms': replay}
        rows.append({'seed': seed, 'backbone_without_search': baseline, 'frozen_stability': stability,
                     'checkpoint_timing': profile_rows})
    mean = {split: {rounds: statistics.mean(r['backbone_without_search'][split][rounds]['macro'] for r in rows)
                    for rounds in ('5', str(LONG_ROUNDS), str(LONG_ROUNDS + 2 * ROUNDS))} for split in SPLITS}
    medians = {arm: {key: statistics.median(r['checkpoint_timing'][arm][key] for r in rows)
                     for key in ('step_matched_ms', 'calibrated_ms')} for arm in ARMS}
    save(args.worlds / 'mechanism_diagnostics.json', {'source_sha256': hashes([Path(__file__)]),
         'discrete_threshold': enumerate_thresholds(), 'backbone_macro': mean, 'timing_medians': medians, 'rows': rows})


if __name__ == '__main__':
    main()
