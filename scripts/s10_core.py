"""Differentiable teaching, support-function diagnostics, and predictive edits."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from s9_optimizer import History, SIZES, adam_step, blocks, constrained, neural_step


RADIUS = .13
HORIZONS = (1, 5, 10)
MARGIN = .025
DIM = 4
FEATURES = 21


def normalized(v):
    return v/v.norm().clamp_min(1e-12)


def radius_bound(v, radius=RADIUS):
    return v * (radius/v.norm().clamp_min(1e-12)).clamp_max(1.)


def teaching(phi, task, ledger, steps=5, derivative=False, conventional=False):
    """Return negative validation losses at the requested horizons."""
    w = task.acquire(919, ledger)
    history = History.reset(w)
    guards = task.bound(w)
    metrics = {}
    for i in range(1, steps+1):
        loss = task.objective(w, task.train)
        g, = torch.autograd.grad(loss, w, create_graph=derivative)
        if conventional:
            step, history = adam_step(w, g, history, loss)
        else:
            step, history = neural_step(phi, w, g, history, loss, w.new_zeros(()), blocks(task.shapes))
        step, resid, check = constrained(w, step, guards, ledger)
        history.update, history.correction = step, resid
        ledger.update(learner_gradients=1, learner_examples=len(task.train.y))
        if not check["verified"]:
            raise RuntimeError("Acquired learner constraint failed")
        w = w+step
        if i in HORIZONS:
            metrics[i] = -task.objective(w, task.valid)
            ledger.update(horizon_scores=1, validation_examples=len(task.valid.y))
        if not derivative:
            w, history = w.detach().requires_grad_(), history.detach()
    return torch.stack(list(metrics.values())), w


def outer(phi, task, ledger):
    p = phi.detach().requires_grad_()
    q, _ = teaching(p, task, ledger, derivative=True)
    g, = torch.autograd.grad(q[-1], p)
    ledger["outer_gradients"] += 1
    return q[-1].detach(), g.detach()


def actual(phi, task, ledger, steps=10, conventional=False):
    value, weights = teaching(phi.detach(), task, ledger, steps, conventional=conventional)
    return value.detach(), weights.detach()


def proposal(editor, target, g, quality, ledger):
    output, _ = neural_step(editor, target, -g, History.reset(target), -quality, target.new_zeros(()), SIZES)
    ledger["editor_calls"] += 1
    return output.detach()


def support(v, normal, slack, radius=RADIUS):
    """Support-point maximizer of a Euclidean ball intersected with a half-space."""
    u = normalized(v)*radius
    d = normal.norm()
    if float(d) <= 1e-12 or float(normal @ u) <= slack:
        return u
    a = normal/d
    boundary = (slack/d).clamp(0., radius)
    base = boundary*a
    return base+(radius**2-boundary.square()).clamp_min(0).sqrt()*normalized(v-(v@a)*a)


def feasible(delta, normal, slack=None):
    slack = delta.new_tensor(MARGIN) if slack is None else slack
    delta = radius_bound(delta)
    n2 = normal.square().sum().clamp_min(1e-12)
    delta = delta-normal*((normal@delta-slack).relu()/n2)
    return radius_bound(delta)


class Guard:
    """One independent protected teaching panel. Check actual non-linear loss."""
    def __init__(self, target, panel, ledger):
        self.target, self.panel = target, panel
        q, normal = outer(target,panel,ledger)
        self.limit = float(q)-MARGIN
        self.normal = -normal

    def apply(self, delta, ledger, actual_check=True):
        checked = feasible(delta,self.normal).detach()
        record = {"raw_norm": float(delta.norm()),"linear_activity": float(self.normal@delta) > MARGIN,
                  "residual": float((checked-delta).norm()), "factor": 1., "verified": None}
        if not actual_check:
            return checked, record
        # One measured check and bounded backtracking. Returning zero is safe.
        for step in range(5):
            factor = .5**step
            q, _ = actual(self.target+factor*checked,self.panel,ledger,5)
            ledger["protected_scores"] += 1
            if float(q[-1]) >= self.limit-1e-7:
                return factor*checked, dict(record,factor=factor,verified=True,protected=float(q[-1]),limit=self.limit)
        return checked*0., dict(record,factor=0.,verified=True,limit=self.limit)


def basis(gradient,momentum,editor_delta,normal):
    precondition = gradient/(gradient.square()+1e-6).sqrt()
    columns = torch.column_stack((normalized(gradient),normalized(momentum),normalized(precondition),
                                  normalized(editor_delta)))
    # Complete any rank-deficient span deterministically using QR. Rank is logged.
    q,r = torch.linalg.qr(columns,mode="reduced")
    return q, int((r.diag().abs()>1e-5).sum())


def context(target,gradient,momentum,normal,quality,b,history):
    vectors = torch.stack((gradient,momentum,normal))
    norms = vectors.norm(dim=1)
    coordinates = torch.stack([b.T@normalized(v) for v in vectors]).flatten()
    return torch.cat((quality.view(1).tanh(),torch.tensor(history,dtype=target.dtype).tanh(),
                      norms.log1p(),target.square().mean().sqrt().view(1),coordinates))


def input_row(z, coef):
    return torch.cat((z,coef/RADIUS))


@dataclass
class Example:
    x: torch.Tensor
    y: torch.Tensor


class Ensemble:
    def __init__(self, seed):
        self.models = []
        self.memory = []
        for i in range(3):
            # Per-seed process, deterministic and independent initialization.
            torch.manual_seed(seed*31+i)
            model = nn.Sequential(nn.Linear(FEATURES+DIM,16),nn.Tanh(),nn.Linear(16,3))
            with torch.no_grad():
                model[-1].weight.mul_(.05)
                model[-1].bias.zero_()
            self.models.append(model)
            self.memory.append(History.reset(torch.cat([p.detach().flatten() for p in model.parameters()])))
        self.replay = []
        self.replay_index = 0

    def state(self):
        return [{name: p.detach().clone() for name,p in m.state_dict().items()} for m in self.models]

    def predict(self,x):
        y = torch.stack([m(x) for m in self.models])
        return y.mean(0), y.std(0,unbiased=False)

    def choose(self,z,b,normal,ledger):
        coef = z.new_zeros(DIM).requires_grad_()
        for _ in range(6):
            mean,spread = self.predict(input_row(z,coef))
            score = mean[1]-.7*spread[1]-.05*coef.square().sum()
            g, = torch.autograd.grad(score,coef)
            ledger["prediction_search_gradients"] += 1
            coef = (b.T@feasible(b@radius_bound(coef+.035*normalized(g)),normal)).detach().requires_grad_()
        delta = feasible(b@coef.detach(),normal)
        with torch.no_grad():
            mean,spread = self.predict(input_row(z,b.T@delta))
        return delta,mean.tolist(),spread.tolist()

    def train(self, data, holdout, editor, ledger, recursive, shuffled=False, downstream=None):
        self.replay.extend(data)
        self.replay = self.replay[-48:]
        x = torch.stack([r.x for r in self.replay])
        y = torch.stack([r.y for r in self.replay])
        if shuffled:
            y = y.roll(1,0)
        held_x = torch.stack([e.x for e in holdout])
        held_y = torch.stack([e.y for e in holdout])
        old_parameters, candidates, states = [], [], []
        for i,(m,state) in enumerate(zip(self.models,self.memory,strict=True)):
            named = list(m.named_parameters())
            shapes = [p.shape for _,p in named]
            lengths = blocks(shapes)
            w = torch.cat([p.detach().flatten() for _,p in named]).requires_grad_()
            def preds(weights, xx):
                params = {name:value.reshape(shape) for (name,_),value,shape in zip(named,weights.split(lengths),shapes,strict=True)}
                return functional_call(m,params,(xx,))
            ids = (torch.arange(len(x))* (2*i+1)+self.replay_index+i)%len(x)
            loss = (preds(w,x[ids])-y[ids]).square().mean()
            g, = torch.autograd.grad(loss,w)
            ledger.update(predictor_training_gradients=1,predictor_training_rows=len(ids))
            if recursive:
                step,next_state = neural_step(editor,w,g,state,loss,w.new_zeros(()),lengths)
            else:
                step,next_state = adam_step(w,g,state,loss,lr=.015)
            step = radius_bound(step,.09)
            with torch.no_grad():
                before = float((preds(w,held_x)-held_y).square().mean())
                after = float((preds(w+step,held_x)-held_y).square().mean())
                old_parameters.append(w.detach())
                candidates.append((w+step).detach() if not recursive or after<=before else w.detach())
                states.append(next_state.detach() if not recursive or after<=before else state)
            ledger["predictor_promotion_scores"] += 2*len(held_x)
        def install(parameters):
            with torch.no_grad():
                for m,v in zip(self.models,parameters,strict=True):
                    torch.nn.utils.vector_to_parameters(v.clone(),m.parameters())
        decision = True
        if recursive and downstream is not None:
            incumbent = downstream(self)
            install(candidates)
            proposed = downstream(self)
            decision = proposed >= incumbent-1e-7
            if not decision:
                install(old_parameters)
        else:
            install(candidates)
        self.replay_index += 1
        if decision:
            self.memory = states
        return decision
