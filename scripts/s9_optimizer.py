"""S9 shared differentiable 32-unit GRU optimizer and constructive Witness."""
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


HIDDEN = 32
INPUTS = 14
SHAPES = ((3*HIDDEN, INPUTS), (3*HIDDEN, HIDDEN), (3*HIDDEN,), (3*HIDDEN,), (1, HIDDEN), (1,))
SIZES = tuple(torch.Size(shape).numel() for shape in SHAPES)
STEPS = 5


def blocks(shapes):
    return tuple(torch.Size(shape).numel() for shape in shapes)


def split(x, shapes):
    return tuple(chunk.reshape(shape) for chunk, shape in zip(x.split(blocks(shapes)), shapes, strict=True))


def init_editor(seed):
    rng = torch.Generator().manual_seed(seed)
    parts = [torch.randn(shape, generator=rng)*.06 for shape in SHAPES]
    parts[-2] *= .03
    parts[-1].zero_()
    return torch.cat([p.flatten() for p in parts])


@dataclass
class History:
    hidden: Tensor
    m: Tensor
    v: Tensor
    step: int
    previous_loss: Tensor
    update: Tensor
    correction: Tensor

    @classmethod
    def reset(cls, w):
        zero = torch.zeros_like(w)
        return cls(w.new_zeros((w.numel(), HIDDEN)), zero, zero, 0, w.new_zeros(()), zero, zero)

    def detach(self):
        return History(self.hidden.detach(), self.m.detach(), self.v.detach(), self.step,
                       self.previous_loss.detach(), self.update.detach(), self.correction.detach())


def context(w, g, history, boundary, lengths):
    pieces = []
    for pw, pg, pu in zip(w.split(lengths), g.split(lengths), history.update.split(lengths), strict=True):
        pieces.append(torch.stack([pw.square().mean().add(1e-8).sqrt(), pg.square().mean().add(1e-8).sqrt(),
                                   pu.square().mean().add(1e-8).sqrt()]).expand(len(pw), 3))
    return torch.cat(pieces).log1p(), boundary.detach().expand_as(w)


def neural_step(phi, w, g, history, loss, boundary, lengths):
    m = .9*history.m+.1*g
    v = .99*history.v+.01*g.square()
    step = history.step+1
    rms = (v/(1-.99**step)+1e-8).sqrt()
    normalized = (m/(1-.9**step))/rms
    global_ctx, c = context(w, g, history, boundary, lengths)
    change = (loss-history.previous_loss)/(1+history.previous_loss.abs())
    inp = torch.column_stack((w.tanh(), g.tanh(), (g/rms).tanh(), normalized.tanh(), m.tanh(),
                              v.log1p(), history.update.tanh(), history.correction.tanh(),
                              change.tanh().expand_as(w), torch.full_like(w, min(step, 10)/10),
                              c.tanh(), global_ctx))
    wi, wh, bi, bh, head, bias = split(phi, SHAPES)
    r0, z0, n0 = F.linear(inp, wi, bi).chunk(3, dim=-1)
    r1, z1, n1 = F.linear(history.hidden, wh, bh).chunk(3, dim=-1)
    reset, keep = (r0+r1).sigmoid(), (z0+z1).sigmoid()
    hidden = keep*history.hidden+(1-keep)*(n0+reset*n1).tanh()
    learned = F.linear(hidden, head, bias).squeeze(-1).tanh()
    proposal = (-.035*normalized-.00035*w+.035*learned).clamp(-.12, .12)
    return proposal, History(hidden, m, v, step, loss, proposal, torch.zeros_like(w))


def adam_step(w, g, history, loss, lr=.035):
    step = history.step+1
    m, v = .9*history.m+.1*g, .99*history.v+.01*g.square()
    proposal = -lr*((m/(1-.9**step))/((v/(1-.99**step)+1e-8).sqrt())+.01*w)
    return proposal, History(history.hidden, m, v, step, loss, proposal, torch.zeros_like(w))


@dataclass(frozen=True)
class Constraint:
    label: str
    loss: object
    maximum: float
    smoothness: float | None = None


def project_set(u, normal, margin, curvature):
    if curvature:
        center = -normal/curvature
        radius_sq = center.square().sum()+2*margin/curvature
        if float(radius_sq.detach()) < 0:
            return None
        direction = u-center
        return center+direction*torch.minimum(torch.ones_like(radius_sq), radius_sq.sqrt()/(direction.norm()+1e-12))
    n2 = normal.square().sum()
    if float(n2.detach()) <= 1e-20:
        return u if margin >= 0 else None
    return u-normal*((normal@u-margin).clamp_min(0)/n2)


def constrained(w, proposal, constraints, ledger):
    """Euclidean projection onto linearized halfspaces or certified smoothness balls."""
    if not constraints:
        return proposal, proposal-proposal, {"factor": 1., "verified": True, "projection": "none"}
    sets = []
    for constraint in constraints:
        value = constraint.loss(w)
        g, = torch.autograd.grad(value, w, retain_graph=False)
        ledger["constraint_gradients"] += 1
        sets.append((g.detach(), constraint.maximum-float(value.detach()), constraint.smoothness))
    delta = proposal
    corrections = [torch.zeros_like(w) for _ in sets]
    feasible = True
    for _ in range(12 if len(sets) > 1 else 1):
        for j, (normal, slack, curvature) in enumerate(sets):
            adjusted = delta+corrections[j]
            next_delta = project_set(adjusted, normal, slack, curvature)
            if next_delta is None:
                feasible = False
                break
            corrections[j] = adjusted-next_delta
            delta = next_delta
        if not feasible:
            break
    fallback_zero = proposal*0.
    if not feasible:
        delta = fallback_zero
    with torch.no_grad():
        for index in range(10):
            factor = 2.**-index
            score = [float(test.loss(w+factor*delta)) for test in constraints]
            ledger["constraint_checks"] += len(score)
            if all(measured <= test.maximum+1e-7 for measured, test in zip(score, constraints, strict=True)):
                break
        else:
            factor, score = 0., [float(test.loss(w)) for test in constraints]
            ledger["constraint_checks"] += len(score)
    checked = factor*delta
    verified = all(v <= test.maximum+1e-7 for v, test in zip(score, constraints, strict=True))
    return checked, proposal-checked, {"factor": factor, "verified": verified, "values": score,
            "limits": [test.maximum for test in constraints], "projection": "curvature" if all(
                test.smoothness is not None for test in constraints) else "linearized_postchecked"}


def coordinate_update(phi, w, g, history, loss, constraints, ledger, *, apply_witness, shuffled=False, lr=None):
    margin = w.new_tensor(min((test.maximum-float(test.loss(w).detach()) for test in constraints), default=0.))
    ledger["constraint_context_checks"] += len(constraints)
    lengths = SIZES if w.numel() == sum(SIZES) else getattr(ledger, "learner_blocks", (w.numel(),))
    u, memory = neural_step(phi, w, g, history, loss, margin if apply_witness else w.new_zeros(()), lengths)
    if lr is not None:
        u, memory = adam_step(w, g, history, loss, lr)
    feasible, correction, check = constrained(w, u, constraints, ledger)
    delta = feasible if apply_witness else u
    memory.update = delta
    if apply_witness:
        memory.correction = correction.roll(1+w.numel()//3) if shuffled else correction
    violation = (u-feasible.detach()).square().mean()
    check["residual_norm"] = float(correction.detach().norm())
    check["proposal_norm"] = float(u.detach().norm())
    check["applied_witness"] = bool(apply_witness)
    ledger["coordinate_updates"] += 1
    return w+delta, memory, violation, check
