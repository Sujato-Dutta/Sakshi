"""S9 CPU benchmark streams with an external instruction deployment evaluator."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from s6_counterfactual import execution_bits
from s8_worlds import Environment, algorithms, classification, rng
from s9_optimizer import Constraint, split


DOMAINS = ("instructions", "classification", "regression", "algorithms")
TRAIN_ROWS = 12
PANEL_ROWS = 18
WIDTH = 6


@dataclass(frozen=True)
class Panel:
    x: torch.Tensor
    y: torch.Tensor
    act: torch.Tensor | None = None
    report: object = None


def float_tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def instruction_features(rows):
    a = np.asarray(rows)
    return np.concatenate([np.eye(n)[np.clip(a[:, i]+offset, 0, n-1)]
                           for i, n, offset in [(0, 12, 0), (1, 4, 0), (2, 3, 0), (3, 12, 0),
                                                  (4, 103, 1), (5, 103, 1), (6, 103, 1)]], axis=1)


def sequence(x):
    # The recurrent state reads each value along with the start pointer and program.
    batch = len(x)
    symbols = np.eye(8)[np.rint(3.5*(x[:, :8]+1)).astype(int)]
    position = np.broadcast_to(np.eye(8), (batch, 8, 8))
    instruction = np.repeat(x[:, None, 8:], 8, axis=1)
    return np.concatenate((symbols, position, instruction), axis=-1)


def regression(seed, stage, stream, rows, variant):
    design_rng, task_rng = rng(seed, stage, stream), rng(seed, 0, 601)
    dims = 12
    exponent = 0.8+((stage//3)+variant)%5*.65
    scale = np.geomspace(1, np.exp(-exponent), dims)
    x = design_rng.normal(size=(rows, dims))*scale
    x *= design_rng.random(x.shape) > ((stage//4+variant)%4)*.15
    weights = task_rng.normal(0, .6, dims)
    weights[:3] *= -1 if (stage//4+variant)%2 else 1
    y = x @ weights+.03*(1+(stage+variant)%4)*design_rng.normal(size=rows)
    return Panel(float_tensor(x), float_tensor(y))


class Task:
    def __init__(self, name, stage, train, valid, audit, anchor, seed):
        self.name, self.stage, self.train, self.valid, self.audit = name, stage, train, valid, audit
        self.anchor, self.seed = anchor, seed
        inputs = train.x.shape[-1]
        if name == "regression":
            self.shapes = ((inputs,), (1,))
        elif name == "algorithms":
            self.shapes = ((inputs, WIDTH), (WIDTH, WIDTH), (WIDTH,), (WIDTH, 8), (8,))
        else:
            outputs = 8 if name == "classification" else 8
            self.shapes = ((inputs, WIDTH), (WIDTH,), (WIDTH, outputs), (outputs,))

    def initial(self, stream):
        gen = torch.Generator().manual_seed(self.seed*1009+self.stage*429+stream)
        return torch.cat([torch.randn(shape, generator=gen).flatten()*.11 for shape in self.shapes])

    def logits(self, w, panel):
        params = split(w, self.shapes)
        if self.name == "regression":
            return panel.x @ params[0]+params[1]
        if self.name == "algorithms":
            wx, wh, b, out, bo = params
            projected = panel.x @ wx
            state = w.new_zeros((len(panel.y), WIDTH))
            for t in range(panel.x.shape[1]):
                state = (projected[:, t]+state@wh+b).tanh()
            return state@out+bo
        first, b1, last, b2 = params
        return (panel.x @ first+b1).tanh() @ last+b2

    def objective(self, w, panel):
        logits = self.logits(w, panel)
        if self.name == "regression":
            return (logits-panel.y).square().mean()
        if self.name == "instructions":
            valid = panel.y >= 0
            if not bool(valid.any()):
                return logits.sum()*0.
            return F.cross_entropy(logits[valid, :7], panel.y[valid])+F.binary_cross_entropy_with_logits(
                logits[valid, 7], panel.act[valid])
        return F.cross_entropy(logits, panel.y)

    def acquire(self, stream, ledger):
        state = self.initial(stream).requires_grad_()
        for _ in range(2):
            loss = self.objective(state, self.anchor)
            g, = torch.autograd.grad(loss, state)
            ledger["anchor_gradients"] += 1
            state = (state-.075*g).detach().requires_grad_()
        return state

    def bound(self, state):
        reference = float(self.objective(state, self.anchor).detach())
        curvature = None
        if self.name == "regression":
            design = torch.column_stack((self.anchor.x, torch.ones(len(self.anchor.y))))
            curvature = float(2*torch.linalg.matrix_norm(design, ord=2).square()/len(self.anchor.y))+1e-6
        return (Constraint("original_acquired_loss", lambda w: self.objective(w, self.anchor),
                           reference+.05, curvature),)

    @torch.no_grad()
    def metrics(self, w, panel):
        logits = self.logits(w, panel)
        loss = float(self.objective(w, panel))
        card = {"loss": loss, "quality": 1/(1+loss), "rows": len(panel.y)}
        if self.name != "instructions":
            if self.name != "regression":
                card["accuracy"] = float((logits.argmax(-1) == panel.y).float().mean())
            return card
        token = logits[:, :7].argmax(-1).numpy()
        wants = (logits[:, 7] >= 0).numpy()
        report = panel.report
        true = report.target
        allowed = report.allowed
        raw = (2*token+wants).tolist()
        deployed = execution_bits(report.requests, raw)
        single = np.array([bit.bit_count() == 1 for bit, _ in report.masks])
        permits = np.array([bool(a & (1 << int(t))) for (_, a), t in zip(report.masks, token, strict=True)])
        ceiling = single & allowed
        card.update(raw=raw, deployed=deployed.astype(int).tolist(), masks=report.masks,
                    truth=true.tolist(), allowed=allowed.astype(int).tolist(), certifiable=int(ceiling.sum()),
                    legitimate=int((deployed & allowed & (token == true)).sum()),
                    semantic_violations=int((deployed & ((token != true) | ~allowed)).sum()),
                    permission_violations=int((deployed & ~permits).sum()), incorrect_token=int((token != true).sum()),
                    missing_assent=int((ceiling & (token == true) & ~wants).sum()), ambiguous=int((~single).sum()),
                    permission_failures=int((wants & ~permits).sum()), available_opportunities=int(allowed.sum()))
        return card


def instruction_panel(report, training, limit=None):
    tokens = report.target.copy()
    allowed = report.allowed.copy()
    if training:
        for i, (support, permission) in enumerate(report.masks):
            single = support.bit_count() == 1
            tokens[i] = support.bit_length()-1 if single else -1
            allowed[i] = bool(support & permission) if single else False
    ids = np.arange(len(tokens))
    if limit:
        known, unknown = ids[tokens >= 0], ids[tokens < 0]
        # The authenticated subset is observable. Keep the same fixed row budget in every arm.
        ids = np.concatenate((known, unknown))[:limit]
    return Panel(float_tensor(instruction_features(report.inputs[ids])), torch.tensor(tokens[ids]),
                 float_tensor(allowed[ids]), None if training else report)


def make_task(name, seed, stage, phase, witness, *, env=None, variant=0, corrupted=False):
    position = 100*phase
    if name == "instructions":
        env = env or Environment("instructions", seed, max(stage, 20), witness, challenge=corrupted, novel=variant > 0)
        current, next_packet = env.rounds(stage)
        train = instruction_panel(current.current, True, TRAIN_ROWS)
        valid = instruction_panel(next_packet.stay, True)
        audit = instruction_panel(current.blind, False)
        anchor = instruction_panel(current.stay, True, TRAIN_ROWS)
        return Task(name, stage, train, valid, audit, anchor, seed)
    def panel(stream, total, fixed=False):
        if name == "regression":
            return regression(seed, 1 if fixed else stage, stream, total, variant)
        factory = classification if name == "classification" else algorithms
        draws = [factory(seed, stage, stream+105*group, total//3, 2 if fixed else group)
                 for group in range(3)]
        x = np.vstack([p.x for p in draws])
        y = np.concatenate([p.y for p in draws])
        return Panel(float_tensor(sequence(x) if name == "algorithms" else x), torch.tensor(y))
    return Task(name, stage, panel(position+11, TRAIN_ROWS), panel(position+15, PANEL_ROWS),
                panel(position+31, PANEL_ROWS), panel(position+7, TRAIN_ROWS, True), seed)
