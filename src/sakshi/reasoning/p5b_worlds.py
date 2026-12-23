"""Competing continuous worlds on a shared, frozen P5-B backbone."""

from typing import NamedTuple

import torch
from torch import nn

from .boolean import UNKNOWN, VARIABLES
from .p5b_data import parse
from .routing import phase_amplitude, solve_route


ARMS = ('single', 'independent', 'clamped', 'random', 'p5a', 'coupled', 'coupled_class_only')
COUPLING = .65
STEP_SIZE = .25
WELL = .25
PHASE = {'epsilon': .15, 'gamma': 1.6, 'steps': 5}


class Formula(NamedTuple):
    variables: torch.Tensor
    signs: torch.Tensor
    mask: torch.Tensor
    unit: torch.Tensor


def formula_from_incidence(inc):
    literals = inc.literals.repeat_interleave(inc.query.shape[1], 0)
    mask = inc.mask.repeat_interleave(inc.query.shape[1], 0)
    mask = mask & (literals[..., 0] != (literals[..., 1] ^ 1))
    return Formula(literals // 2, 1 - 2 * (literals % 2), mask, literals[..., 0] == literals[..., 1])


def clause_terms(formula, z):
    """Return expected violated clauses and their derivative per literal occurrence."""
    idx = formula.variables[:, None].expand(-1, z.shape[1], -1, -1)
    signs = formula.signs[:, None]
    truth_failure = (1 - signs * z.gather(-1, idx.flatten(-2)).unflatten(-1, idx.shape[-2:])) / 2
    left, right = truth_failure.unbind(-1)
    unit, mask = formula.unit[:, None], formula.mask[:, None]
    loss = torch.where(unit, left, left * right) * mask
    left_slope = torch.where(unit, 1., right)
    right_slope = torch.where(unit, 0., left)
    gradient = -.5 * signs * torch.stack((left_slope, right_slope), -1) * mask[..., None]
    return loss, idx, gradient


def query_value(z, indicator):
    return (z * indicator[:, None]).sum(-1)


def disagreement(z, indicator):
    first, second = query_value(z, indicator).unbind(-1)
    return (1 - first * second) / 2


def energy_and_gradient(formula, z, unary, indicator, strength):
    clauses, idx, dclause = clause_terms(formula, z)
    penalty = WELL / 4 * (z.square() - 1).square() - unary * z
    local = clauses.sum(-1) + penalty.sum(-1)
    slope = torch.zeros_like(z).scatter_add(-1, idx.flatten(-2), dclause.flatten(-2))
    slope = slope + WELL * (z.square() - 1) * z - unary
    energy = local.sum(-1)
    if strength:
        contrasts = query_value(z, indicator).flip(-1)
        energy = energy - strength * disagreement(z, indicator)
        slope = slope + strength / 2 * contrasts[..., None] * indicator[:, None]
    return energy, slope


def hard_spins(z):
    return torch.where(z >= 0, 1., -1.)


def assignment_objective(z, formula, indicator, labels):
    # Evaluate discrete worlds in the forward pass and use a straight-through derivative.
    spins = z + (hard_spins(z) - z).detach()
    violated, _, _ = clause_terms(formula, spins)
    safety = violated.sum(-1) / formula.mask.sum(-1).clamp_min(1)[:, None]
    undecided = labels.flatten() == UNKNOWN
    opposite = ((1 - disagreement(spins, indicator)) * undecided).sum() / undecided.sum().clamp_min(1)
    return safety.mean() + .35 * opposite + .03 * (1 - z.abs()).square().mean()


def clamp_opposite(z, indicator):
    direction = indicator.new_tensor((1., -1.))[None, :, None] * indicator[:, None]
    return z * (1 - indicator[:, None]) + direction


class Worlds(nn.Module):
    def __init__(self, backbone, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f'Unknown world mechanism {arm}')
        self.backbone = backbone.requires_grad_(False)
        self.arm = arm
        width = 2 * (backbone.workspace.width + 1)
        self.initial = nn.Linear(width, 2)
        self.unary = nn.Linear(width, 1)
        self.reader = nn.Sequential(nn.Linear(width + 6, width), nn.Tanh(), nn.Linear(width, 3))
        nn.init.zeros_(self.reader[-1].weight)
        nn.init.zeros_(self.reader[-1].bias)

    def forward(self, premises, queries, prefix, rounds, *, noise=None, coupling=None, diagnostics=False):
        inc = parse(premises, queries)
        formula = formula_from_incidence(inc)
        with torch.no_grad():
            state = self.backbone.workspace(inc, prefix)
            query_context = self.backbone.query_context(state, inc.query)
            base = self.backbone.read(state, inc.query)
        variable_features = state.reshape(len(state), VARIABLES, -1)
        replicas = inc.query.shape[1]
        initial = self.initial(variable_features).tanh().transpose(1, 2).repeat_interleave(replicas, 0)
        unary = .12 * self.unary(variable_features).tanh().squeeze(-1).repeat_interleave(replicas, 0)[:, None]
        q = inc.query.flatten()
        indicator = torch.nn.functional.one_hot(q // 2, VARIABLES).to(initial.dtype)
        query_sign = 1 - 2 * (q % 2)
        strength = COUPLING if self.arm in ('coupled', 'coupled_class_only') else 0.
        if coupling is not None:
            strength = coupling
        route_open = initial.new_zeros(len(q))

        center = initial.mean(1)
        if self.arm == 'single':
            z = center[:, None]
        elif self.arm == 'random':
            if noise is None or noise.shape != center.shape:
                raise ValueError('Random branches require paired noise per query and variable')
            offset = .35 * torch.nn.functional.normalize(noise, dim=-1)
            z = torch.stack((center + offset, center - offset), 1).clamp(-1, 1)
        elif self.arm == 'p5a':
            def residual(values):
                local, _, _ = clause_terms(formula, values[:, None])
                return local[:, 0] / formula.mask.sum(-1, keepdim=True).clamp_min(1).sqrt()

            route = solve_route(residual, center.detach(), indicator * query_sign[:, None], **PHASE)
            chi = (route.lower + route.upper - route.residual.square()) / 2
            amplitude = phase_amplitude(chi, PHASE['gamma'], 5.) * route.open
            offset = route.direction * amplitude
            z = torch.stack((center + offset, center - offset), 1).clamp(-1, 1)
            route_open = route.open.flatten().to(z.dtype)
        else:
            z = clamp_opposite(initial, indicator) if self.arm == 'clamped' else initial

        residuals = []
        energies = []
        total_rounds = 2 * rounds if self.arm == 'single' else rounds
        midpoint = None
        for index in range(total_rounds):
            energy, gradient = energy_and_gradient(formula, z, unary, indicator, strength)
            candidate = (z - STEP_SIZE * gradient).clamp(-1, 1)
            if self.arm == 'clamped':
                candidate = clamp_opposite(candidate, indicator)
            if diagnostics:
                residuals.append((candidate - z).abs().amax(dim=(1, 2)).detach())
                energies.append(energy.detach())
            z = candidate
            if self.arm == 'single' and index + 1 == rounds:
                midpoint = z

        if diagnostics:
            final, _ = energy_and_gradient(formula, z, unary, indicator, strength)
            energies.append(final.detach())
        if midpoint is not None:
            z = torch.cat((midpoint, z), 1)
        violation, _, _ = clause_terms(formula, z)
        soft_cost = violation.sum(-1) / formula.mask.sum(-1).clamp_min(1)[:, None]
        score = query_value(z, indicator) * query_sign[:, None]
        # The classification head is exchange invariant across the two worlds.
        discrete_reader = torch.cat((score.sort(-1).values, soft_cost.sort(-1).values,
                                     (score * soft_cost).sum(-1, keepdim=True),
                                     (score[:, :1] - score[:, 1:]).abs()), -1)
        correction = self.reader(torch.cat((query_context.flatten(0, 1), discrete_reader), -1)).reshape_as(base)
        detail = {'formula': formula, 'indicator': indicator}
        if diagnostics:
            detail.update(energies=torch.stack(energies), residuals=torch.stack(residuals), route_open=route_open,
                          soft_cost=soft_cost, query_score=score)
        return base + correction, z, detail
