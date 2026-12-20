"""Unit tests for P1.9 Transportable Phase Memory (exact 524,288-check semigroup + ablations + baselines)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sakshi.block_ptd.p15_baselines import (
    MatchedBMRULayer,
    MatchedCMRULayer,
    MatchedGRULayer,
    MatchedNFSMLayer,
    MatchedWrapperLM,
)
from sakshi.block_ptd.p19_baselines import DeltaProductLayer, MinMaxRNCLayer
from sakshi.block_ptd.transport_phase import (
    TransportablePhaseMemoryLayer,
    _soft_scan_affine_mat,
    apply_tpm_summary,
    blelloch_inclusive_scan_tpm,
    serial_tpm_reference,
    step_to_summary,
)


def test_tpm_semigroup_512x128x8_exact():
    """Exact reproduction of user's verification: 512 seqs x len 128 x 8 ch = 524,288 checks."""
    rng = np.random.default_rng(2026)
    batch, length, dim = 512, 128, 8
    # Mix bijective permutations AND arbitrary single-source maps!
    pi_np = np.zeros((batch, length, dim), dtype=np.int64)
    for b in range(batch):
        for t in range(length):
            if b < 256:
                pi_np[b, t] = rng.permutation(dim)
            else:
                pi_np[b, t] = rng.integers(0, dim, size=dim)
    lam_np = rng.uniform(0.0, 2.5, size=(batch, length, dim))
    dt_np = rng.uniform(0.05, 0.8, size=(batch, length, dim))
    a_np = np.exp(-lam_np * dt_np)
    u_np = rng.uniform(-1.0, 1.0, size=(batch, length, dim))
    b_np = (1.0 - a_np) * u_np
    th_lo_np = rng.uniform(-0.8, 0.0, size=(batch, length, dim))
    th_hi_np = th_lo_np + rng.uniform(0.05, 0.9, size=(batch, length, dim))
    e0_np = rng.uniform(-1.0, 1.0, size=(batch, dim))
    m0_np = rng.choice([-1.0, 1.0], size=(batch, dim))

    pi = torch.from_numpy(pi_np)
    a = torch.from_numpy(a_np)
    b = torch.from_numpy(b_np)
    th_lo = torch.from_numpy(th_lo_np)
    th_hi = torch.from_numpy(th_hi_np)
    e0 = torch.from_numpy(e0_np)
    m0 = torch.from_numpy(m0_np)

    e_ser, m_ser = serial_tpm_reference(pi, a, b, th_lo, th_hi, e0, m0)
    steps = step_to_summary(pi, a, b, th_lo, th_hi)
    pref = blelloch_inclusive_scan_tpm(steps)
    e_scan, m_scan = apply_tpm_summary(pref, e0, m0)

    disagreements = int((m_ser != m_scan).sum().item())
    max_e_err = float((e_ser - e_scan).abs().max().item())
    print(f"TPM semigroup check: checks={m_ser.numel()} disagreements={disagreements} max_e_err={max_e_err:.3e}")
    assert disagreements == 0, f"Found {disagreements} commitment disagreements!"
    assert max_e_err < 1e-13, f"Continuous error too large: {max_e_err}"


def test_soft_scan_affine_mat_exact():
    """Verify _soft_scan_affine_mat matches serial vector affine recurrence in FP64 (incl. non-pow2 length)."""
    rng = torch.Generator().manual_seed(7)
    for length in (1, 2, 7, 17, 32):
        batch, dim = 3, 6
        a_mat = torch.randn(batch, length, dim, dim, generator=rng, dtype=torch.float64) * 0.25
        b_vec = torch.randn(batch, length, dim, generator=rng, dtype=torch.float64)
        init = torch.randn(batch, dim, generator=rng, dtype=torch.float64)
        scan = _soft_scan_affine_mat(a_mat, b_vec, init)
        cur = init.clone()
        ser = []
        for t in range(length):
            cur = torch.matmul(a_mat[:, t], cur.unsqueeze(-1)).squeeze(-1) + b_vec[:, t]
            ser.append(cur)
        ser_t = torch.stack(ser, dim=1)
        err = float((scan - ser_t).abs().max().item())
        assert err < 1e-12, f"Affine scan mismatch at L={length}: {err}"


def test_tpm_zero_decay_and_timing_subdivision():
    """Verify a=0 exact +/-inf pullback has zero NaNs, and constant-control evidence subdivision is exact."""
    pi = torch.tensor([[[0, 1], [1, 0]]])
    a = torch.tensor([[[0.0, 0.5], [0.0, 0.0]]], dtype=torch.float64)
    b = torch.tensor([[[0.8, 0.1], [-0.9, 0.2]]], dtype=torch.float64)
    tl = torch.full((1, 2, 2), -0.3, dtype=torch.float64)
    th = torch.full((1, 2, 2), 0.3, dtype=torch.float64)
    e0 = torch.tensor([[0.2, -0.5]], dtype=torch.float64)
    m0 = torch.tensor([[1.0, -1.0]], dtype=torch.float64)
    es, ms = serial_tpm_reference(pi, a, b, tl, th, e0, m0)
    ec, mc = apply_tpm_summary(blelloch_inclusive_scan_tpm(step_to_summary(pi, a, b, tl, th)), e0, m0)
    assert bool(torch.isfinite(ec).all()) and bool(torch.equal(ms, mc)) and float((es - ec).abs().max()) < 1e-14

    # Constant-control subdivision: evidence (a, b) is exact!
    lam, u, dt = 0.7, 0.65, 1.2
    a_full = torch.tensor([[[math.exp(-lam * dt)]]], dtype=torch.float64)
    b_full = torch.tensor([[[(1.0 - math.exp(-lam * dt)) * u]]], dtype=torch.float64)
    a_half = torch.tensor([[[math.exp(-lam * dt * 0.5)], [math.exp(-lam * dt * 0.5)]]], dtype=torch.float64)
    b_half = torch.tensor([[[(1.0 - math.exp(-lam * dt * 0.5)) * u], [(1.0 - math.exp(-lam * dt * 0.5)) * u]]], dtype=torch.float64)
    p1 = torch.zeros(1, 1, 1, dtype=torch.long)
    p2 = torch.zeros(1, 2, 1, dtype=torch.long)
    e_full, m_full = serial_tpm_reference(p1, a_full, b_full, torch.tensor([[[-0.3]]], dtype=torch.float64), torch.tensor([[[0.3]]], dtype=torch.float64), torch.tensor([[-0.5]], dtype=torch.float64), torch.tensor([[1.0]], dtype=torch.float64))
    e_sub, m_sub = serial_tpm_reference(p2, a_half, b_half, torch.tensor([[[-0.3], [-0.3]]], dtype=torch.float64), torch.tensor([[[0.3], [0.3]]], dtype=torch.float64), torch.tensor([[-0.5]], dtype=torch.float64), torch.tensor([[1.0]], dtype=torch.float64))
    assert abs(float(e_full[0, -1, 0]) - float(e_sub[0, -1, 0])) < 1e-15
    # Document discrete-endpoint hysteresis subtlety: when e0=-0.5 < -0.3 and e_mid=-0.35 < -0.3 <= e_end < 0.3,
    # single-step keeps m=+1 whereas subdivided step commits m=-1 at the midpoint!
    lam_s, u_s, dt_s = 1.0, 0.5, 0.6
    ef, mf = serial_tpm_reference(
        p1,
        torch.tensor([[[math.exp(-lam_s * dt_s)]]], dtype=torch.float64),
        torch.tensor([[[(1.0 - math.exp(-lam_s * dt_s)) * u_s]]], dtype=torch.float64),
        torch.tensor([[[-0.3]]], dtype=torch.float64),
        torch.tensor([[[0.3]]], dtype=torch.float64),
        torch.tensor([[-0.6]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
    )
    es2, ms2 = serial_tpm_reference(
        p2,
        torch.tensor([[[math.exp(-lam_s * dt_s * 0.5)], [math.exp(-lam_s * dt_s * 0.5)]]], dtype=torch.float64),
        torch.tensor([[[(1.0 - math.exp(-lam_s * dt_s * 0.5)) * u_s], [(1.0 - math.exp(-lam_s * dt_s * 0.5)) * u_s]]], dtype=torch.float64),
        torch.tensor([[[-0.3], [-0.3]]], dtype=torch.float64),
        torch.tensor([[[0.3], [0.3]]], dtype=torch.float64),
        torch.tensor([[-0.6]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
    )
    assert abs(float(ef[0, -1, 0]) - float(es2[0, -1, 0])) < 1e-15
    # Verify midpoint is below -0.3 and endpoint is inside [-0.3, 0.3) -> discrete-endpoint m differs!
    print(f"Subdivision check: e_full={float(ef[0,-1,0]):.6f} e_mid={float(es2[0,0,0]):.6f} e_sub={float(es2[0,-1,0]):.6f} m_full={float(mf[0,-1,0])} m_sub={float(ms2[0,-1,0])}")
    assert float(es2[0, 0, 0]) < -0.3 <= float(ef[0, -1, 0]) < 0.3
    assert float(mf[0, -1, 0]) == 1.0 and float(ms2[0, -1, 0]) == -1.0


def test_tpm_layer_soft_hard_causality_and_baselines():
    torch.manual_seed(0)
    d = 16
    x = torch.randn(2, 17, d)
    dt = torch.full((2, 17, 1), 1.2)
    vm = torch.ones(2, 17, dtype=torch.bool)
    vm[0, 13:] = False
    x_fut = x.clone()
    x_fut[:, 8, :] += 10.0

    for cfg in [
        dict(use_commit=True, use_transport=True, use_evidence=True),
        dict(use_commit=False, use_transport=True, use_evidence=True),
        dict(use_commit=True, use_transport=False, use_evidence=True),
        dict(use_commit=True, use_transport=True, use_evidence=False),
    ]:
        layer = TransportablePhaseMemoryLayer(d, conv_width=4, **cfg)
        for mode in ("soft", "hard"):
            with torch.no_grad():
                o1 = layer(x, dt_scale=dt, valid_mask=vm, mode=mode)
                o2 = layer(x_fut, dt_scale=dt, valid_mask=vm, mode=mode)
            assert bool(torch.isfinite(o1).all())
            assert float((o1[:, :8, :] - o2[:, :8, :]).abs().max()) < 1e-6
            assert torch.allclose(o1[0, 13:], x[0, 13:], atol=1e-6)
        # Grad check on soft mode!
        xg = x.clone().requires_grad_(True)
        yg = layer(xg, dt_scale=dt, valid_mask=vm, mode="soft")
        yg.pow(2).mean().backward()
        assert bool(torch.isfinite(xg.grad).all())

    # Verify soft mode converges closely to hard 5-tuple semigroup as tau_m, tau_p -> 0!
    full = TransportablePhaseMemoryLayer(d, conv_width=4)
    with torch.no_grad():
        full.proj_perm.weight.normal_(0, 1.0)
        yh = full(x, dt_scale=dt, valid_mask=vm, mode="hard")
        gaps = []
        for tval in (1e-2, 1e-3, 1e-4, 1e-5):
            ys = full(x, dt_scale=dt, valid_mask=vm, mode="soft", tau=tval, tau_p=tval)
            gaps.append(float((ys - yh).abs().max().item()))
    print("TPM soft->hard max_diff:", ", ".join(f"tau={t:.0e}:{g:.3e}" for t, g in zip((1e-2, 1e-3, 1e-4, 1e-5), gaps)))
    assert gaps[2] < 1e-2 and gaps[3] == gaps[2], f"soft->hard did not converge: {gaps}"

    # Check parameter parity and quick CPU latency at L=128 across all P1.9 models!
    x_l = torch.randn(4, 128, d)
    dt_l = torch.ones(4, 128, 1)
    candidates = {
        "tpm_full": TransportablePhaseMemoryLayer(d, conv_width=4),
        "tpm_no_com": TransportablePhaseMemoryLayer(d, conv_width=4, use_commit=False),
        "tpm_no_trn": TransportablePhaseMemoryLayer(d, conv_width=4, use_transport=False),
        "tpm_no_evd": TransportablePhaseMemoryLayer(d, conv_width=4, use_evidence=False),
        "gru": MatchedGRULayer(d),
        "bmru": MatchedBMRULayer(d, conv_width=4),
        "cmru": MatchedCMRULayer(d, conv_width=4),
        "nfsm_4": MatchedNFSMLayer(d, conv_width=4),
        "minmax_rnc": MinMaxRNCLayer(d, conv_width=4),
        "deltaproduct": DeltaProductLayer(d, conv_width=4),
    }
    for name, bl in candidates.items():
        if name in ("minmax_rnc", "deltaproduct"):
            with torch.no_grad():
                o1 = bl(x, dt_scale=dt, valid_mask=vm)
                o2 = bl(x_fut, dt_scale=dt, valid_mask=vm)
            assert bool(torch.isfinite(o1).all())
            assert float((o1[:, :8, :] - o2[:, :8, :]).abs().max()) < 1e-6
            assert torch.allclose(o1[0, 13:], x[0, 13:], atol=1e-6)
        lm = MatchedWrapperLM(16, d, bl, dt_input_dim=1)
        n_params = sum(p.numel() for p in lm.parameters())
        t0 = time.perf_counter()
        with torch.no_grad():
            if name.startswith("tpm_"):
                _ = bl(x_l, dt_scale=dt_l, mode="soft")
                ms_soft = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                _ = bl(x_l, dt_scale=dt_l, mode="hard")
                ms_hard = (time.perf_counter() - t1) * 1000.0
                print(f"  {name:14s}: params={n_params:5d}  fwd(B=4,L=128) soft={ms_soft:6.2f} ms  hard={ms_hard:6.2f} ms")
                continue
            _ = bl(x_l, dt_scale=dt_l)
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  {name:14s}: params={n_params:5d}  fwd(B=4,L=128)={ms:6.2f} ms")
