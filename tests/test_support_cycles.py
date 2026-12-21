import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ptd_cyclic import calibrated_boundary, ring_examples, train
from sakshi.block_ptd.collective_phase import ARMS
from sakshi.block_ptd.cyclic_phase import RING_ARMS, ring_jacobian
from sakshi.block_ptd.support_reasoner import SupportReasoner
from sakshi.block_ptd.support_tasks import least_support, sample_support


def test_support_labels_preserve_alternative_sources_and_reject_ungrounded_cycles():
    for mode in ("merge", "retract"):
        graph = sample_support(np.random.default_rng(981), 32, 8, mode, audit=True)
        changed = (graph.prior != graph.target).any(-1)
        assert not (changed & ~graph.downstream).any()
        assert (graph.downstream & ~changed).any()
    parents = np.array([[2], [0], [1]])
    signs = np.ones_like(parents)
    premises = np.array([[True, False], [False, False], [False, False]])
    assert least_support(parents, signs, premises)[:, 0].all()
    assert not least_support(parents, signs, np.zeros_like(premises)).any()


def test_support_processors_use_the_same_budget():
    torch.set_num_threads(1)
    graph = sample_support(np.random.default_rng(81), 6, 3, "retract", audit=True)
    counts = []
    for arm in ARMS:
        model = SupportReasoner(arm)
        before, after = model.support_forward(*graph[:4], 3)
        assert before.shape == after.shape == graph.target.shape
        torch.nn.functional.binary_cross_entropy_with_logits(after, graph.target.float()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        counts.append((sum(p.numel() for p in model.parameters()), model.carried_bytes_per_node))
    assert len(set(counts)) == 1


def test_cycle_has_a_simple_critical_mode_with_negative_local_derivatives():
    result = calibrated_boundary()
    assert abs(result["derivative"] - 1.) < 1e-10
    assert result["cubic_normal_form_coefficient"] < 0.
    assert result["cut_vs_sham"]["cut"]["target_magnitude"] < 1e-6
    assert result["cut_vs_sham"]["sham"]["target_magnitude"] > .49
    z = torch.rand(7, dtype=torch.float64, requires_grad=True)
    observed = torch.autograd.functional.jacobian(lambda v: -.6 * v - v.pow(3) + .85 * v.roll(1), z)
    torch.testing.assert_close(observed, ring_jacobian(z, .6, 1., .85))


def test_cyclic_task_pairing_and_scalar_budgets():
    torch.set_num_threads(1)
    (old, cue, target), revised = ring_examples(np.random.default_rng(91), 16, 6)
    assert ((old == -target).all(-1) == revised).all()
    assert ((cue.abs() > 1.).any(-1) == revised).all()
    results = [train(arm, 931, 2) for arm in RING_ARMS]
    for field in ("train_hash", "held_hash", "params", "state_bytes"):
        assert len({row[field] for row in results}) == 1
