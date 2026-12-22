"""Replay historical S1 protected endpoints through the supplied risk evaluator."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

from sakshi.recursive.s1_tasks import EpisodeEvaluator
from sakshi_s1 import LAB, OPERATOR_KEY, ROOT, SUPPLIED, fingerprint, write
from s1b_archive import load_archive, read
from s2_witness_measurement import QUERY, conditional_risk, historical_replay, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/s2')
    args = parser.parse_args()
    baseline = read(args.output/'historical_replay.json')
    reproduction = args.output/'reproduction/supplied'
    source = reproduction/'sakshi_witness_audit.py'
    run = read(reproduction/'run.json')
    assert run['exit_code'] == 0 and run['sha256'] == fingerprint(source)
    spec = spec_from_file_location('supplied_witness_audit', source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate()
    differences = []

    def supplied_loss(evaluator, task, weights):
        if task.family == 'operator':
            return conditional_risk(evaluator, task, weights)
        teacher = task.x[QUERY] @ task.anchor
        z = predictions(evaluator, task, weights)
        loss = (module.protected_loss('logistic', teacher, z) if task.family == 'linear_classification'
                else .5*module.protected_loss('mse', teacher, z, noise_variance=.12**2))
        differences.append(abs(loss-conditional_risk(evaluator, task, weights)))
        return float(loss)

    sys.path.insert(0, str(LAB))
    from experiment import back, forward, sample

    snapshots, _ = load_archive(ROOT/'results/s1')
    original = read(ROOT/'results/s1/pilot/manifest.json')
    with np.load(SUPPLIED, allow_pickle=False) as weights:
        evaluator = EpisodeEvaluator(sample, forward, back, logit(weights[OPERATOR_KEY]))
    replay = historical_replay(evaluator, snapshots, original['retention_tolerance'], original['improvement_floor'],
                               conditional_evaluator=supplied_loss)
    assert replay['summary'] == baseline['summary']
    for new, old in zip(replay['rows'], baseline['rows']):
        for stage in ('gate', 'blind'):
            for mode, row in new[stage]['measurements'].items():
                prior = old[stage]['measurements'][mode]
                assert all(row[k] == prior[k] for k in ('harmful', 'would_accept', 'acquired_violation'))
                assert np.allclose(list(row['family_change'].values()), list(prior['family_change'].values()),
                                   atol=1e-12, rtol=0)
    assert differences and max(differences) < 1e-12
    replay.update({'supplied_source_sha256': fingerprint(source),
                   'supplied_statistical_endpoints': len(differences), 'max_risk_error_vs_independent': max(differences),
                   'integration_source_sha256': {p.name: fingerprint(p) for p in
                                                 (Path(__file__), Path(__file__).with_name('s2_witness_measurement.py'))}})
    write(args.output/'supplied_historical_replay.json', replay)
    print(f"Replayed {len(replay['rows'])} historical proposals using {len(differences)} supplied risk evaluations.")
    print(f"Maximum error versus independently computed conditional risk: {max(differences):.3g}")


if __name__ == '__main__':
    main()
