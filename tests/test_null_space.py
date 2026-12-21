import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ptd_p3 import audit
from sakshi.block_ptd.null_phase import RingNullMemory, SupportEquilibrium, cubic_flow
from sakshi.block_ptd.null_space import directed_equilibrium, functional_equilibrium
from sakshi.block_ptd.support_tasks import sample_support


def test_structural_rank_changes_and_incremental_transport():
    result = audit()
    assert result["random_edits"] == 1000 and result["max_edit_error"] < 1e-12
    assert result["ring_nullities"] == [2, 1, 0]
    assert result["protected_source"]["directed"] == -.5


def test_fixed_constraint_memory_dynamics_and_residual_are_separate():
    w = np.array([[.25, .75, 0.], [.4, .6, 0.], [.5, 0., .2]])
    d, values = np.array([0., 0., .3]), np.array([0., 0., .4])
    equilibrium = directed_equilibrium(w, d, values)
    a = np.eye(3) - (1. - d[:, None]) * w
    x = np.array([.35, -.6, .7])
    m = equilibrium.left.T @ x
    r = a @ x - d * values
    cubic = .5 * m - m**3
    vel = -.4 * r + equilibrium.right @ cubic
    np.testing.assert_allclose(equilibrium.left.T @ vel, cubic)
    np.testing.assert_allclose(a @ vel, -.4 * a @ r)
    np.testing.assert_allclose(equilibrium.left.T @ equilibrium.right, [[1.]])


def test_phase_flow_subdivides_and_grounding_overrides_old_memory():
    x = torch.linspace(-1., 1., 51, dtype=torch.float64)
    a = x.new_tensor(.4)
    torch.testing.assert_close(cubic_flow(cubic_flow(x, a, 2.), a, 3.), cubic_flow(x, a, 5.))
    model = RingNullMemory("null_phase").eval()
    old = torch.ones(1, 2, 24)
    pulse = torch.zeros_like(old)
    pulse[0, 0, 2] = -1.5
    result, accept = model(old, pulse, 24, 304, return_acceptance=True)
    assert accept.tolist() == [[[1.], [0.]]]
    assert (result[0, 0] < -.9).all() and (result[0, 1] > .9).all()


def test_proof_counts_distinguish_retraction_and_redundancy():
    torch.set_num_threads(1)
    graph = sample_support(np.random.default_rng(8017), 16, 16, "retract", audit=True)
    model = SupportEquilibrium()
    output = model(graph.parents, graph.edge, graph.update)
    assert torch.equal(output >= 0., graph.target)


def test_linear_work_solver_matches_scc_reference_on_inferred_graphs():
    rng = np.random.default_rng(914)
    for _ in range(24):
        predecessor = rng.integers(0, 32, size=32)
        mask = rng.random(32) < .08
        values, prior = (rng.normal(size=32) for _ in range(2))
        w = np.eye(32)[predecessor]
        reference = directed_equilibrium(w, mask, values)
        result, groups, free = functional_equilibrium(predecessor, mask, values, prior)
        np.testing.assert_allclose(result, reference.reproject(prior), atol=1e-12)
        assert len(np.unique(groups[free])) == reference.nullity
