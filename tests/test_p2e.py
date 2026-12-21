import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ptd_p2e import audit, payload
from sakshi.block_ptd.collective_phase import CollectiveReasoner
from sakshi.block_ptd.collective_tasks import sample_chains


def test_symbolic_chains_equal_parameter_counts_and_single_edge_causality():
    torch.set_num_threads(1)
    results = audit()
    assert results["symbolic_labels"] > 10_000
    assert len(set(results["active_parameter_counts"].values())) == 1


def test_focal_fold_perturbations_are_matched_and_respect_predecessor_direction():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    model = CollectiveReasoner("collective").double()
    batch = sample_chains(np.random.default_rng(614), 7, 8, audit=True)
    state, graph = model.prepare(*payload(batch))
    mask = ((batch.old != batch.target) & (batch.depth == 4)).unsqueeze(-1)
    prior_sign = torch.where(state >= 0., 1., -1.).to(state)
    # Use a positive old branch and an opposing field large enough to exercise clipping.
    static = graph.static.clone()
    static[..., -8:] = -3.
    graph = graph._replace(static=static)
    prior_sign = torch.where(mask, 1., prior_sign)
    normal, _, _ = model.step(state, graph, graph.new_root)
    first, second = state, state
    applied = False
    for _ in range(14):
        _, base_density, fold = model.step(first, graph, graph.new_root)
        first, blocked, _ = model.step(first, graph, graph.new_root, "block", prior_sign, mask)
        second, sham, _ = model.step(second, graph, graph.new_root, "sham", prior_sign, mask)
        selected = mask.expand_as(state)
        torch.testing.assert_close((blocked + sham)[selected], (2 * base_density)[selected], rtol=1e-12, atol=1e-12)
        assert (blocked[selected] >= -fold[selected]).all()
        applied |= bool((blocked[selected] > base_density[selected]).any())
        torch.testing.assert_close(first[batch.depth < 4], second[batch.depth < 4], atol=0., rtol=0.)
        assert torch.isfinite(normal).all()
    assert applied
