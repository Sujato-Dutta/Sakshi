import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ptd_p2c import audit, make_model
from sakshi.block_ptd.associative_phase import MATRIX_ARMS
from sakshi.block_ptd.revision_tasks import PRESSURE_SPLIT, SPLITS, sample_revision


def test_canonical_legacy_labels_and_matrix_scan_against_serial_oracles():
    torch.set_num_threads(1)
    report = audit()
    assert report["legacy_oracle_rows"] == 3840
    assert max(report["parallel_serial_fp64_max_error"].values()) < 1e-12


def test_clock_counterfactuals_and_stress_labels():
    for split in (*SPLITS, PRESSURE_SPLIT):
        data = sample_revision(np.random.default_rng(117), 16, split, audit=True)
        assert data.revision.any() and data.retention.any()
        assert not (data.revision & data.retention).any()
        assert (data.labels[data.revision | data.retention] >= 0).all()
        if split.startswith("clock_"):
            assert torch.equal(data.tokens[::2], data.tokens[1::2])
            assert torch.equal(data.labels[::2] != data.labels[1::2], data.revision[::2])
            assert (data.delta[::2] != data.delta[1::2]).any(dim=1).all()


def test_matrix_arms_share_parameters_and_input_controls():
    torch.set_num_threads(1)
    data = sample_revision(np.random.default_rng(119), 4)
    controls, budgets = [], []
    for arm in MATRIX_ARMS:
        torch.manual_seed(123)
        model = make_model(arm)
        controls.append(model.controls(data.tokens, data.delta)[1:3])
        budgets.append(sum(p.numel() for p in model.parameters()))
        logits = model(data.tokens, data.delta)
        keep = data.labels >= 0
        torch.nn.functional.cross_entropy(logits[keep], data.labels[keep]).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(set(budgets)) == 1
    for a, b in controls[1:]:
        torch.testing.assert_close(a, controls[0][0], rtol=0., atol=0.)
        torch.testing.assert_close(b, controls[0][1], rtol=0., atol=0.)


def test_hard_forward_matches_deployment_and_learns_thresholds():
    data = sample_revision(np.random.default_rng(160), 4, "train_pressure", audit=True)
    model = make_model("adaptive_st")
    model.train()
    logits, _, phase = model(data.tokens, data.delta, return_trace=True)
    deployed, _, deployed_phase = model(data.tokens, data.delta, hard=True, return_trace=True)
    assert torch.equal(phase, deployed_phase)
    torch.testing.assert_close(logits, deployed, rtol=0., atol=0.)
    keep = data.labels >= 0
    torch.nn.functional.cross_entropy(logits[keep], data.labels[keep]).backward()
    assert model.center.grad.abs() > 0.
    assert model.adaptive.weight.grad.norm() > 0.
