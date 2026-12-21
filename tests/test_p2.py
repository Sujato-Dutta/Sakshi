"""Regression tests for paired experiments and the new recurrent execution paths."""
import io
import sys
import tarfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from p2_physionet import evaluate, measurements
from ptd_p2 import build, fit_width, phase_arguments
from sakshi.block_ptd.p19_baselines import DeltaProductLayer
from sakshi.block_ptd.role_transport import QUERY, SWAP, WRITE, _replay, adjacent_role_bank, sample_role_transport
from sakshi.block_ptd.tasks import VAL_1, _paired_summary, _sample_long_dwell_discrete
from sakshi.block_ptd.transport_phase import (
    TransportablePhaseMemoryLayer, apply_tpm_summary, blelloch_inclusive_scan_tpm,
    diagonal_hard_two_pass, serial_tpm_reference, step_to_summary,
)


def test_diagonal_two_pass_matches_five_tuple_at_representable_boundaries():
    def column(values):
        return torch.tensor(values, dtype=torch.float64).reshape(1, -1, 1)

    # Low equality holds, high equality writes +1, and zero-decay writes are allowed.
    a, b = column([.5, .5, 0., .5, 0., 1.]), column([.25, -.25, -.5, .5, 0., 0.])
    low, high = column([-.125] * 6), column([.25] * 6)
    e0, m0 = column([0.])[:, 0], column([-1.])[:, 0]
    pi = torch.zeros_like(a, dtype=torch.long)
    serial = serial_tpm_reference(pi, a, b, low, high, e0, m0)
    five = apply_tpm_summary(blelloch_inclusive_scan_tpm(step_to_summary(pi, a, b, low, high)), e0, m0)
    two = diagonal_hard_two_pass(a, b, low, high, e0, m0)
    assert serial[1].flatten().tolist() == [1., 1., -1., 1., 1., 1.]
    for first, second, third in zip(serial, five, two, strict=True):
        assert torch.equal(first, second) and torch.equal(first, third)


def test_near_threshold_rounding_can_differ_from_five_tuple():
    a = torch.ones(1, 1, 1, dtype=torch.float64)
    e0 = torch.full_like(a[:, 0], .1)
    b = torch.full_like(a, .2)
    hi = a * e0[:, None] + b
    lo = torch.zeros_like(hi)
    m0 = -torch.ones_like(e0)
    pi = torch.zeros_like(a, dtype=torch.long)
    serial = serial_tpm_reference(pi, a, b, lo, hi, e0, m0)
    five = apply_tpm_summary(step_to_summary(pi, a, b, lo, hi), e0, m0)
    two = diagonal_hard_two_pass(a, b, lo, hi, e0, m0)
    assert serial[1].item() == two[1].item() == 1.
    assert five[1].item() == -1.


def test_interval_commitment_subdivision_with_fixed_drive():
    gen = torch.Generator().manual_seed(82)
    shape = (17, 1, 9)
    evidence = 2. * torch.rand(17, 9, dtype=torch.float64, generator=gen) - 1.
    commitment = torch.where(evidence > 0., -1., 1.)
    drive = 2. * torch.rand(shape, dtype=torch.float64, generator=gen) - 1.
    low, high = torch.full_like(drive, -.3), torch.full_like(drive, .3)
    rate = .01 + 7. * torch.rand(shape, dtype=torch.float64, generator=gen)

    def step(state, intervals, continuous=True):
        exponent = -rate * torch.tensor(intervals, dtype=rate.dtype).reshape(1, -1, 1)
        a, b = exponent.exp(), -exponent.expm1() * drive
        lo, hi = low.expand_as(a), high.expand_as(a)
        sequence = diagonal_hard_two_pass(a, b, lo, hi, *state, continuous=continuous)
        return tuple(t[:, -1] for t in sequence)

    coarse = step((evidence, commitment), [1.])
    fine = step((evidence, commitment), [.25, .125, .5, .125])
    torch.testing.assert_close(coarse[0], fine[0], rtol=0., atol=5e-16)
    assert torch.equal(coarse[1], fine[1])


@pytest.mark.parametrize("scan", ["five_tuple", "two_pass"])
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_prefill_matches_streaming_with_ragged_and_internal_mask(scan, mode):
    torch.manual_seed(37)
    model = TransportablePhaseMemoryLayer(7, use_transport=False, hard_scan=scan).double()
    x = torch.randn(2, 19, 7, dtype=torch.float64)
    dt = torch.rand(2, 19, 1, dtype=torch.float64)
    mask = torch.ones(2, 19, dtype=torch.bool)
    mask[0, 6] = False
    mask[1, 15:] = False
    with torch.no_grad():
        whole, end = model(x, dt_scale=dt, valid_mask=mask, mode=mode, return_state=True)
        pieces = []
        state = None
        for start, stop in ((0, 1), (1, 8), (8, 12), (12, 19)):
            output, state = model(x[:, start:stop], dt_scale=dt[:, start:stop], valid_mask=mask[:, start:stop],
                                  mode=mode, state=state, return_state=True)
            pieces.append(output)
        torch.testing.assert_close(torch.cat(pieces, dim=1), whole)
        for actual, expected in zip(state, end, strict=True):
            torch.testing.assert_close(actual, expected)
        assert sum(array.numel() for array in state) == len(x) * model.carried_state_floats(19)


def test_true_diagonal_ablations_and_odd_width_routing():
    torch.manual_seed(12)
    phase = build("phase", 16, 1)
    x = torch.randint(1, 16, (2, 9))
    expected = {name: tensor.clone() for name, tensor in phase.state_dict().items()}
    for name in ("no_commit", "no_evidence", "no_hysteresis"):
        torch.manual_seed(12)
        ablated = build(name, 16, 1)
        assert not ablated.mixer.use_transport
        assert all(torch.equal(expected[key], actual) for key, actual in ablated.state_dict().items())
        logits = ablated(x)
        logits.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in ablated.parameters() if p.grad is not None)
    layer = TransportablePhaseMemoryLayer(7)
    assert bool((layer.perm_bank.sort(dim=-1).values == torch.arange(7)).all())
    data = torch.randn(2, 11, 7)
    padded = torch.zeros(2, 11, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for mode in ("hard", "soft"):
            assert torch.equal(layer(data, valid_mask=padded, mode=mode), data)


def test_lm_streaming_exposes_bounded_mixer_state():
    model = build("phase", 16, 4).double().eval()
    tokens = torch.tensor([[5, 6, 4, 12, 9, 14]])
    with torch.no_grad():
        full = model(tokens, mode="hard")
        first, state = model(tokens[:, :2], mode="hard", return_state=True)
        second, state, trace = model(tokens[:, 2:], mode="hard", state=state, return_state=True,
                                     return_diagnostics=True)
    torch.testing.assert_close(torch.cat((first, second), dim=1), full)
    assert sum(value.numel() for value in state) == model.mixer.carried_state_floats(6)
    assert "gap_mean" in trace


def test_deltaproduct_proxy_matches_serial_delta_rule():
    torch.manual_seed(85)
    layer = DeltaProductLayer(5, state_dim=3, n_householder=2, conv_width=1).double()
    x = torch.randn(2, 9, 5, dtype=torch.float64)
    dt = torch.rand(2, 9, 1, dtype=torch.float64) * 2.
    z, _ = layer.conv(layer.norm(x + layer.dt_proj(dt)))
    keys = torch.nn.functional.normalize(layer.proj_k(z).reshape(2, 9, 2, 3), dim=-1, eps=1e-6)
    values = layer.proj_v(z).reshape(2, 9, 2, 3).tanh()
    beta = layer.proj_beta(z).sigmoid() * dt
    query = torch.nn.functional.normalize(layer.proj_q(z), dim=-1, eps=1e-6)
    state = x.new_zeros(2, 3, 3)
    observed = []
    for t in range(x.shape[1]):
        for j in range(2):
            k, v = keys[:, t, j], values[:, t, j]
            error = v - torch.einsum("bk,bkv->bv", k, state)
            state = state + beta[:, t, j, None, None] * k[..., None] * error[:, None]
        observed.append(torch.einsum("bk,bkv->bv", query[:, t], state))
    expected = x + layer.out_proj(layer.proj_g(z).sigmoid() * torch.stack(observed, dim=1))
    torch.testing.assert_close(layer(x, dt_scale=dt), expected, rtol=1e-12, atol=1e-12)


def test_deltaproduct_against_published_gradient_objective():
    # DeltaProduct v7, section 3.1. Distinct axes and noncommuting keys expose transposed writes.
    torch.manual_seed(189)
    layer = DeltaProductLayer(5, state_dim=3, n_householder=3, conv_width=1).double()
    x = torch.randn(1, 6, 5, dtype=torch.float64)
    dt = torch.tensor([0., 1., 2., 2.5, .4, 1.2], dtype=x.dtype).view(1, -1, 1)
    valid = torch.tensor([[True, True, False, True, True, True]])
    z, _ = layer.conv(layer.norm(x + layer.dt_proj(dt)), valid_mask=valid)
    keys = torch.nn.functional.normalize(layer.proj_k(z).view(6, 3, 3), dim=-1, eps=1e-6).detach()
    values = layer.proj_v(z).view(6, 3, 3).tanh().detach()
    rate = layer.proj_beta(z)[0].sigmoid().detach() * dt[0].clamp(0, 2)
    query = torch.nn.functional.normalize(layer.proj_q(z), dim=-1, eps=1e-6)

    state = x.new_zeros(3, 3)
    swapped = state.clone()
    correct_reads, swapped_reads = [], []
    for t, (key_row, value_row, rate_row) in enumerate(zip(keys, values, rate, strict=True)):
        if valid[0, t]:
            for k, v, beta in zip(key_row, value_row, rate_row, strict=True):
                state.requires_grad_(True)
                loss = (state.T @ k - v).square().sum() / 2
                (gradient,) = torch.autograd.grad(loss, state)
                state = state.detach() - beta * gradient
                swapped = (torch.eye(3, dtype=x.dtype) - beta * torch.outer(k, k)) @ swapped
                swapped = swapped + beta * torch.outer(v, k)
        correct_reads.append(state.T @ query[0, t])
        swapped_reads.append(swapped.T @ query[0, t])
    gate = layer.proj_g(z).sigmoid()

    def residual(reads):
        return torch.where(valid.unsqueeze(-1), x + layer.out_proj(gate * torch.stack(reads)), x)

    observed = layer(x, dt_scale=dt, valid_mask=valid)
    torch.testing.assert_close(observed, residual(correct_reads), rtol=1e-12, atol=1e-12)
    assert (observed - residual(swapped_reads)).abs().max() > 1e-3


def test_p2_contradictions_keep_the_inputs_matched_across_clock_conditions():
    from p2_paired import contradictory_trials
    from sakshi.block_ptd.tasks import ANS_0, ROLE_0, VAL_0

    slow = contradictory_trials(301, 96, .9)
    fast = contradictory_trials(301, 96, 2.5)
    for kind in slow:
        x, short_dt, query, labels = slow[kind]
        other_x, long_dt, other_query, other_labels = fast[kind]
        assert torch.equal(x[:, :-1], other_x[:, :-1])
        assert torch.equal(query, other_query)
        assert ((short_dt != long_dt).sum(dim=(1, 2)) == 2).all()
        assert (x[:, 31] == x[:, 62]).all() and (x[:, 31] >= ROLE_0).all()
        for values, y in ((x, labels), (other_x, other_labels)):
            assert (values[:, -1] == y[:, 0]).all()
            assert (y[:, 0] == ANS_0).sum() * 2 == len(y)
        assert torch.equal(labels[:, 0] - ANS_0, x[:, 32] - VAL_0)
        assert torch.equal(other_labels[:, 0] - ANS_0, x[:, 63] - VAL_0)
        assert ((labels[:, 0] != other_labels[:, 0]) == (kind == "conflict")).all()


def test_pending_evidence_and_queries_have_transport_specific_counterfactuals():
    tokens = [WRITE + 1, SWAP, QUERY + 1, WRITE + 3, QUERY + 1]
    # An unfinished positive write moves from role 0 to role 1 on the swap.
    duration = [5, 1, 1, 3, 1]
    assert _replay(tokens, duration, 4) == [0, 1]
    assert _replay(tokens, duration, 4, "commitment") == [0, 0]
    assert _replay(tokens, duration, 4, "none") == [0, 0]
    for roles in (4, 8):
        x, dt, queries, outcomes, transport, pending, routes = sample_role_transport(
            np.random.default_rng(42), 64, roles, queries=8, gap=8, swaps=5)
        assert bool((x.gather(1, queries) >= QUERY).all()) and set(outcomes.flatten().tolist()) == {0, 1}
        assert transport.any() and pending.any()
        assert routes.max() == roles - 1
        assert (adjacent_role_bank(16, roles).sort(dim=-1).values == torch.arange(16)).all()
        assert (dt[x == 0] == 0).all()


def test_dwell_generator_when_requested_length_is_too_short():
    x, _, query, targets = _sample_long_dwell_discrete(np.random.default_rng(42), 256, 17, 20)
    assert (x[:, :query[0]].eq(VAL_1).sum(dim=1) == 17).all()
    for row, target in zip(x.tolist(), targets[:, 0].tolist(), strict=True):
        longest = max(map(len, "".join("1" if token == VAL_1 else "0" for token in row).split("0")))
        assert (longest >= 17) == (target == 11)


def test_auc_ties_and_large_paired_sign_flip_are_well_defined():
    tied = measurements(np.array([1., 0., 1., 0.]), np.zeros(4))
    assert tied["auroc"] == tied["average_precision"] == .5
    result = _paired_summary([.9] * 24, [.8] * 24)
    assert 0 < result["p_sign_flip"] < .001 and not result["sign_flip_exact"]
    with pytest.raises(ValueError):
        _paired_summary([.9] * 3, [.8])


def test_irregular_pipeline_with_publisher_format_fixture(tmp_path):
    for split, offset, count in (("a", 100, 12), ("b", 200, 6)):
        labels = ["RecordID,In-hospital_death"]
        with tarfile.open(tmp_path / f"set-{split}.tar.gz", "w:gz") as archive:
            for row in range(count):
                record = offset + row
                body = (f"Time,Parameter,Value\n00:00,RecordID,{record}\n00:00,Age,66\n"
                        f"00:07,HR,{60 + row}\n01:51,Temp,37.1\n01:51,Height,-1\n").encode()
                member = tarfile.TarInfo(f"set-{split}/{record}.txt")
                member.size = len(body)
                archive.addfile(member, io.BytesIO(body))
                labels.append(f"{record},{row % 2}")
        (tmp_path / f"Outcomes-{split}.txt").write_text("\n".join(labels), encoding="utf-8")
    args = Namespace(data_dir=tmp_path, seed=42, width=16, model="phase", lr=.01, steps=2, batch=3)
    result = evaluate(args, torch.device("cpu"), build, phase_arguments)
    assert result["n_train"] == 10 and result["metrics"]["official_b"]["n"] == 6
    assert len(result["publisher_inputs"]) == 4
    assert 0. <= result["metrics"]["official_b"]["auroc"] <= 1.


def test_scale_targets_have_matched_parameter_budgets():
    for target in (100_000, 500_000, 1_000_000):
        for name in ("phase", "gru", "attention"):
            width = fit_width(name, target, 4)
            model = build(name, width, 4)
            params = sum(parameter.numel() for parameter in model.parameters())
            assert abs(params / target - 1.) <= .08
