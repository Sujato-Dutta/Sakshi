"""CPU-only development and frozen confirmation for query-directed PTD."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from scipy.stats import t
import torch
from torch.nn import functional as F

from sakshi.reasoning.boolean import UNKNOWN, enumeration_labels, sample, satisfaction_loss, tensorize
from sakshi.reasoning.model import ARMS, RoutingConfig, make_model
from sakshi.reasoning.routing import phase_amplitude


ROOT = Path(__file__).resolve().parents[1]
DEV = (1301, 1302, 1303)
CONFIRM = tuple(range(1401, 1413))
OPERATIONS = {arm: 4 if arm == 'transformer' else 6 for arm in ARMS}
GEOMETRY = ('phase', 'fixed')
DIRECTION = ('gradient', 'random', 'entropy')
LATENCY_BATCH = 8


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def rng_for(seed, split):
    return np.random.default_rng(np.random.SeedSequence([672510, seed, split]))


def examples(seed, split, count):
    rng = rng_for(seed, split)
    if split == 3:
        return [sample(rng, int(rng.integers(5, 9)), 'diamond' if i % 2 else 'connected')
                for i in range(count)]
    return [sample(rng, int(rng.integers(2, 5)), 'connected' if i % 2 else 'chain') for i in range(count)]


def fingerprint(problems):
    return hashlib.sha256(json.dumps(problems, separators=(',', ':')).encode()).hexdigest()


def peak_rss_mib():
    if platform.system() != 'Windows':
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2**20 if platform.system() == 'Darwin' else 1024)
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak', 'current', 'paged_peak', 'paged',
                                              'nonpaged_peak', 'nonpaged', 'pagefile', 'pagefile_peak')]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    if read(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        return counters.peak / 2**20
    return None


def noise_for(seed, batch, width=32):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((3 * batch, 1), generator=generator), torch.randn((3 * batch, width), generator=generator)


def train(arm, seed, batches, routing, budget, assignment_weight=0.):
    torch.manual_seed(seed)
    model = make_model(arm, max(OPERATIONS[arm], budget))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    started = time.perf_counter()
    for index, (premises, queries, labels) in enumerate(batches):
        updates = budget if index % 2 else OPERATIONS[arm]
        noise = noise_for(seed * 5000 + index, len(queries)) if arm in DIRECTION else None
        logits, worlds, _ = model(premises, queries, routing=routing, updates=updates, random_values=noise)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        if assignment_weight:
            loss = loss + assignment_weight * satisfaction_loss(worlds, premises, queries, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return model.eval(), {'seconds': time.perf_counter() - started, 'last_loss': float(loss.detach()),
                          'last_grad_norm': float(nnorm), 'parameters': sum(p.numel() for p in model.parameters()),
                          'last_batch_gradient_parameters': sum(p.numel() for p in model.parameters() if p.grad is not None)}


@torch.no_grad()
def latency(model, inputs, routing, updates, repeats):
    # Move tensors and random draws outside timing for every model.
    noise = noise_for(42429, len(inputs[0])) if model.arm in DIRECTION else None
    for _ in range(3):
        model(*inputs[:2], routing=routing, updates=updates, random_values=noise)
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model(*inputs[:2], routing=routing, updates=updates, random_values=noise)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def local_audit(model, premises, queries, routing):
    """Only the diagnostic uses one dense Jacobian, detached from task scoring."""
    from torch.func import jacrev
    clauses, _, mask = model.tokens(premises[:1], queries[:1])
    summary = (clauses * mask[..., None]).sum(1) / mask.sum(1)[:, None]
    state = torch.zeros_like(summary)
    for _ in range(model.prefix):
        state = model.step(state, torch.zeros_like(state), summary, clauses, model.key(clauses), mask)
    j = jacrev(lambda workspace: model.residual(workspace[None], summary)[0])(state[0]).double()
    s = torch.linalg.svdvals(j)
    return {'numerical_rank': int((s > 1e-6).sum()), 'frobenius_norm': float(s.norm()),
            'condition_number': float(1 + (s.max() ** 2) / routing.epsilon)}


def assignment_pair(worlds, problem, query):
    answers = []
    for world in worlds:
        def truth(literal):
            return bool(world[abs(literal) - 1]) == (literal > 0)
        if not all(truth(a) or truth(b) for a, b in problem.clauses):
            return False
        answers.append(truth(query))
    return answers[0] != answers[1]


@torch.no_grad()
def evaluate(model, problems, routing, updates):
    predicted, gold, all_stats = [], [], {}
    pair_valid = 0
    open_group = {'forced': [], 'unknown': []}
    failures = []
    depth_correct = {}
    for start in range(0, len(problems), LATENCY_BATCH):
        group = problems[start:start + LATENCY_BATCH]
        premises, queries, labels = tensorize(group)
        noise = noise_for(41222 + start, len(group)) if model.arm in DIRECTION else None
        outputs, worlds, details = model(premises, queries, routing=routing, updates=updates,
                                         random_values=noise, diagnostics=True)
        guesses = outputs.argmax(-1)
        for name, values in details.items():
            all_stats.setdefault(name, []).append(values.detach().float().flatten())
        if 'open' in details:
            open_group['forced'].extend(details['open'][labels.flatten() != UNKNOWN].float().tolist())
            open_group['unknown'].extend(details['open'][labels.flatten() == UNKNOWN].float().tolist())
        for row, problem in enumerate(group):
            for col, (query, label) in enumerate(zip(problem.queries, problem.labels)):
                guess = int(guesses[row, col])
                if label == UNKNOWN:
                    pair_valid += assignment_pair(worlds[row, col] > 0, problem, query)
                else:
                    depth_correct.setdefault(str(problem.proof_depth), []).append(int(label == guess))
                if label != guess and len(failures) < 4:
                    failures.append({'premises': problem.tokens, 'query': query, 'label': label,
                                     'prediction': guess, 'family': problem.family, 'proof_depth': problem.proof_depth})
        gold.append(labels.flatten())
        predicted.append(guesses.flatten())
    labels, guesses = torch.cat(gold), torch.cat(predicted)
    accuracy = [float((guesses == labels)[labels == i].float().mean()) for i in range(3)]
    diagnostics = {}
    for name, chunks in all_stats.items():
        values = torch.cat(chunks)
        diagnostics[name] = {'mean': float(values.mean()), 'min': float(values.min()), 'max': float(values.max())}
    if open_group['unknown']:
        diagnostics['branch_rates_by_label'] = {name: statistics.mean(values) for name, values in open_group.items()}
    if model.arm in GEOMETRY:
        audit_inputs = tensorize(problems[:1])
        diagnostics['dense_local_audit'] = local_audit(model, *audit_inputs[:2], routing)
    return {'macro': statistics.mean(accuracy), 'forced': statistics.mean(accuracy[:2]), 'class_accuracy': accuracy,
            'witness_pair_valid': pair_valid / len(problems), 'diagnostics': diagnostics,
            'forced_by_proof_depth': {depth: statistics.mean(hits) for depth, hits in depth_correct.items()},
            'work': {'prefix_updates_per_premise': model.prefix if hasattr(model, 'prefix') else 0,
                     'refinement_or_layers_per_query': updates,
                     'paired_paths_per_query': diagnostics.get('open', {}).get('mean', 0.),
                     'jvp_vjp_pairs_per_router_batch': routing.steps + 1 if model.arm in GEOMETRY else 0},
            'examples': failures}


def batch_data(seed, steps, batch):
    problems = examples(seed, 1, steps * batch)
    batches = [tensorize(problems[i:i + batch]) for i in range(0, len(problems), batch)]
    return batches, fingerprint(problems)


def calibrate(batch):
    cases = examples(1299, 2, 48)
    training, _ = batch_data(1299, 64, batch)
    model, _ = train('single', 1299, training, RoutingConfig(), OPERATIONS['single'])
    model.arm = 'phase'
    premises, queries, _ = tensorize(cases)
    with torch.no_grad():
        rc = RoutingConfig(epsilon=.003, steps=8)
        _, _, details = model(premises, queries, routing=rc, diagnostics=True)
        target_chi = float(details['chi'].median())
        rc = replace(rc, gamma=max(1.0001, 1 / max(.05, target_chi)))
        _, _, details = model(premises, queries, routing=rc, diagnostics=True)
        amplitudes = phase_amplitude(details['chi'][details['open']], rc.gamma, rc.beta)
        fixed = float(amplitudes.median()) if amplitudes.numel() else .10
        rc = replace(rc, fixed_amplitude=fixed, split_rate=float(details['open'].float().mean()))
    # Use a fixed long-shape development probe for budgeting, independent of held metrics.
    probe = tensorize(examples(1299, 3, LATENCY_BATCH))
    target = latency(model, probe, rc, OPERATIONS['phase'], repeats=19)
    budgets = OPERATIONS.copy()
    timings = {'phase': {str(OPERATIONS['phase']): target}}
    for arm in ARMS[1:]:
        candidate = make_model(arm).eval()
        depths = ([OPERATIONS[arm]] if arm == 'fixed' else [4, 6, 8, 12, 16, 20] if arm == 'transformer'
                  else [6, 10, 16, 22, 30, 40, 52])
        measurements = {depth: latency(make_model(arm, depth).eval() if arm == 'transformer' else candidate,
                                       probe, rc, depth, 11) for depth in depths}
        budgets[arm] = min(measurements, key=lambda depth: abs(measurements[depth] - target))
        timings[arm] = {str(depth): latency for depth, latency in measurements.items()}
    return rc, budgets, {'timing_probe': timings, 'calibration_sha256': fingerprint(cases),
                         'chi_min': float(details['chi'].min()), 'chi_max': float(details['chi'].max())}


def paired(rows, arm, control, field):
    first = {r['seed']: r['latency_ood'][field] for r in rows if r['arm'] == arm}
    second = {r['seed']: r['latency_ood'][field] for r in rows if r['arm'] == control}
    differences = [first[seed] - second[seed] for seed in sorted(first.keys() & second.keys())]
    mean = statistics.mean(differences)
    error = float(t.ppf(.975, len(differences) - 1)) * statistics.stdev(differences) / len(differences)**.5
    return {'mean': mean, 'ci95': [mean - error, mean + error], 'seed_differences': differences}


def audit_fixture():
    rng = rng_for(1298, 0)
    for family in ('chain', 'connected', 'diamond'):
        for _ in range(40):
            problem = sample(rng, 2, family)
            if enumeration_labels(problem.clauses, problem.queries) != problem.labels:
                raise RuntimeError('Independent labels disagree')
    return {'enumeration_problems': 120, 'scc_agreement': 1.0, 'symbolic_ceiling': 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('develop', 'confirm'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'p5a')
    parser.add_argument('--steps', type=int, default=144)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--eval-size', type=int, default=96)
    parser.add_argument('--assignment-weight', type=float, default=0.)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.eval_size) < 1 or args.assignment_weight < 0:
        parser.error('Use positive sizes and a nonnegative assignment weight')
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    source_files = sorted((ROOT / 'src/sakshi/reasoning').glob('*.py')) + [Path(__file__)]
    source_hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source_files}
    options = {'steps': args.steps, 'batch': args.batch, 'eval_size': args.eval_size,
               'assignment_weight': args.assignment_weight}
    manifest_path = output / f'{args.stage}_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['options'] != options or manifest['source_sha256'] != source_hashes:
            parser.error('Resume with the frozen source and options or choose a fresh output directory')
    elif args.stage == 'develop':
        audit = audit_fixture()
        route, budgets, tuning = calibrate(args.batch)
        manifest = {'options': options, 'source_sha256': source_hashes, 'seeds': list(DEV), 'arms': list(ARMS),
                    'audit': audit, 'routing': asdict(route), 'latency_budget': budgets,
                    'operation_budget': OPERATIONS, 'development_calibration': tuning,
                    'fallback': 'closed', 'auxiliary_training': 'none' if args.assignment_weight == 0 else 'satisfaction',
                    'advancement': {'minimum_ood_gain': .03, 'minimum_ci_lower': 0, 'maximum_forced_loss': .01,
                                    'latency_ratio_range': [.85, 1.15], 'phase_equivalence_margin': .015}}
    else:
        development = json.loads((output / 'develop_summary.json').read_text(encoding='utf-8'))
        if not development['feasible']:
            parser.error('Development feasibility did not pass. Diagnose on development data before confirmation.')
        manifest = json.loads((output / 'develop_manifest.json').read_text(encoding='utf-8'))
        if manifest['source_sha256'] != source_hashes or manifest['options'] != options:
            parser.error('Confirmation requires the unchanged development source and options')
        control = development['primary_comparator']
        manifest.update(seeds=list(CONFIRM), arms=list(dict.fromkeys(('phase', 'fixed', control, 'gradient'))),
                        primary_comparator=control)
    seeds, arms = manifest['seeds'], manifest['arms']
    routing = RoutingConfig(**manifest['routing'])
    budgets = manifest['latency_budget']
    batch_sets = {}
    hashes = {}
    for seed in seeds:
        batches, train_hash = batch_data(seed, args.steps, args.batch)
        id_set, ood_set = (examples(seed, split, args.eval_size) for split in (2, 3))
        batch_sets[seed] = (batches, id_set, ood_set)
        hashes[str(seed)] = {'training': train_hash, 'id': fingerprint(id_set), 'ood': fingerprint(ood_set)}
    if 'data_sha256' in manifest and manifest['data_sha256'] != hashes and manifest_path.exists():
        parser.error('Frozen data fingerprints changed')
    manifest.update(data_sha256=hashes, cpu_threads=1, torch=str(torch.__version__),
                    python=platform.python_version(), platform=platform.platform())
    save(manifest_path, manifest)
    rows = []
    for seed, arm in ((seed, arm) for seed in seeds for arm in arms):
        path = output / f'{args.stage}_{seed}_{arm}.json'
        if path.exists():
            rows.append(json.loads(path.read_text(encoding='utf-8')))
            continue
        batches, id_set, ood_set = batch_sets[seed]
        model, cost = train(arm, seed, batches, routing, budgets[arm], args.assignment_weight)
        checkpoint = output / f'{args.stage}_{seed}_{arm}.pt'
        if args.stage == 'confirm':
            torch.save(model.state_dict(), checkpoint)
        probe = tensorize(ood_set[:LATENCY_BATCH])
        operation_ms = latency(model, probe, routing, OPERATIONS[arm], 19)
        latency_ms = latency(model, probe, routing, budgets[arm], 19)
        result = {'seed': seed, 'arm': arm, 'training': cost, 'operation_cpu_ms': operation_ms,
                  'latency_cpu_ms': latency_ms, 'process_peak_rss_mib': peak_rss_mib(),
                  'id': evaluate(model, id_set, routing, budgets[arm]),
                  'latency_ood': evaluate(model, ood_set, routing, budgets[arm])}
        result['operation_ood'] = (result['latency_ood'] if budgets[arm] == OPERATIONS[arm]
                                   else evaluate(model, ood_set, routing, OPERATIONS[arm]))
        if arm == 'phase':
            model.arm = 'fixed'
            result['fixed_amplitude_replay'] = evaluate(model, ood_set, routing, budgets[arm])
        save(path, result)
        rows.append(result)
        print(f'{args.stage} {seed} {arm}: OOD {result["latency_ood"]["macro"]:.3f}, '
              f'forced {result["latency_ood"]["forced"]:.3f} at {latency_ms:.2f} ms', flush=True)
    means = {}
    for arm in arms:
        matching = [row for row in rows if row['arm'] == arm]
        means[arm] = {scope: {key: statistics.mean(r[scope][key] for r in matching)
                              for key in ('macro', 'forced', 'witness_pair_valid')}
                      for scope in ('id', 'operation_ood', 'latency_ood')}
        for metric in ('latency_cpu_ms', 'operation_cpu_ms', 'process_peak_rss_mib'):
            values = [r[metric] for r in matching if r[metric] is not None]
            means[arm][metric] = statistics.median(values) if values else None
    comparable = [a for a in arms if a != 'phase' and
                  .85 <= means[a]['latency_cpu_ms'] / means['phase']['latency_cpu_ms'] <= 1.15]
    selected = max(comparable, key=lambda a: means[a]['latency_ood']['macro']) if comparable else None
    summary = {'means': means, 'rows': rows, 'latency_comparable': comparable}
    if args.stage == 'develop':
        phase_rows = [row for row in rows if row['arm'] == 'phase']
        split_rates = [row['latency_ood']['diagnostics']['open']['mean'] for row in phase_rows]
        phase_accuracy = means['phase']['id']
        checks = {'some_learning': phase_accuracy['macro'] > .40 and phase_accuracy['forced'] > .40,
                  'route_used_without_saturation': all(.05 <= rate <= .95 for rate in split_rates),
                  'matched_latency_comparator': selected is not None}
        summary.update(feasible=all(checks.values()), feasibility_checks=checks, primary_comparator=selected)
    else:
        selected = manifest['primary_comparator']
        primary, forced = (paired(rows, 'phase', selected, field) for field in ('macro', 'forced'))
        summary.update(primary_comparator=selected, primary=primary, forced=forced,
                       amplitude=paired(rows, 'phase', 'fixed', 'macro'),
                       geometry=paired(rows, 'phase', 'gradient', 'macro'),
                       advance=selected in comparable and primary['mean'] >= .03 and primary['ci95'][0] > 0
                       and forced['mean'] >= -.01)
    save(output / f'{args.stage}_summary.json', summary)


if __name__ == '__main__':
    main()
