import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ptd_p2d import audit
from sakshi.block_ptd.consolidation_memory import ARMS, ConsolidationMemory, _delta_affine
from sakshi.block_ptd.interference_tasks import sample_interference


def test_interference_oracle_and_equal_budgets():
    torch.set_num_threads(1)
    report = audit()
    assert report["symbolic_queries"] > 1000
    assert max(report["max_parallel_serial_evidence_error_fp64"].values()) < 1e-12
    assert len(set(report["budgets"].values())) == 1
    assert report["budgets"]["evidence"][0] == 128


def test_addressed_deltaproduct_matches_the_residual_delta_rule():
    torch.manual_seed(18)
    controls = torch.randn(2, 5, 14, dtype=torch.float64)
    elapsed = 3. * torch.rand(2, 5, 4, 1, dtype=torch.float64)
    elapsed[..., 0, :] = 0.
    a, b = _delta_affine(controls, elapsed)
    start = torch.randn_like(b)
    reference = start.clone()
    for step in controls.split(7, dim=-1):
        key, value, coefficient = step.split((2, 4, 1), dim=-1)
        key = torch.nn.functional.normalize(key, dim=-1).unsqueeze(2)
        error = value.tanh().unsqueeze(2) - (reference * key.unsqueeze(-1)).sum(-2)
        beta = coefficient.sigmoid().unsqueeze(2) * elapsed.clamp_max(2.)
        reference = reference + beta.unsqueeze(-1) * key.unsqueeze(-1) * error.unsqueeze(-2)
    torch.testing.assert_close(a @ start + b, reference, atol=1e-12, rtol=1e-12)
    assert torch.equal(reference[..., 0, :, :], start[..., 0, :, :])


def test_models_receive_identical_routing_and_elapsed_time():
    data = sample_interference(np.random.default_rng(551), 4, "partial", 3, audit=True)
    reference = None
    for arm in ARMS:
        torch.manual_seed(312)
        model = ConsolidationMemory(arm)
        actual = model.memory_inputs(*data[:4])
        if reference is None:
            reference = actual
        for current, expected in zip(actual, reference, strict=True):
            assert torch.equal(current, expected)


def test_factorial_conflict_pairs_match_terminal_total_across_conditions():
    durations = []
    for load, cadence in ((0, 2), (2, 4), (9, 8)):
        sample = sample_interference(np.random.default_rng(3117), 20, "conflict", load, audit=True, cadence=cadence)
        assert torch.equal(sample.event[::2], sample.event[1::2])
        assert torch.equal(sample.answer[::2] != sample.answer[1::2], sample.revised[::2])
        total = []
        for y, dt in zip(sample.revised, sample.clock, strict=True):
            query = int(y.nonzero().item())
            total.append(dt[query - cadence:query].double().sum())
        durations.append(torch.stack(total))
    for duration in durations[1:]:
        torch.testing.assert_close(duration, durations[0], rtol=0., atol=1e-6)
