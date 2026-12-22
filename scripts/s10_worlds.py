"""S10 restored structured learner and qualified recurrent sequence family."""
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F

from s6_counterfactual import execution_bits, prepare_panel
from s8_worlds import Environment, algorithms, reveal
from s9_optimizer import Constraint, split
from s9_worlds import Panel, Task, float_tensor, make_task


DOMAINS = ("instructions", "classification", "regression", "algorithms")
WIDTH = 7


@dataclass(frozen=True)
class StructuredPanel:
    x: torch.Tensor
    y: torch.Tensor
    act: torch.Tensor
    report: object
    features: torch.Tensor


def structured_panel(report, contract, authenticated):
    x = torch.tensor(report.inputs, dtype=torch.long)
    n = len(x)
    columns = [contract.features(report.inputs, np.full(n, k)) for k in range(WIDTH)]
    masks = np.asarray(report.masks)
    support, allow = masks[:, 0], masks[:, 1]
    singleton = (support & (support-1)) == 0
    certified = np.where(singleton, np.log2(support).astype(int), -1)
    label = certified if authenticated else report.target
    action = (support & allow) != 0 if authenticated else report.allowed
    return StructuredPanel(x, torch.tensor(label), float_tensor(action), report, float_tensor(np.stack(columns, axis=1)))


class Structured(Task):
    def __init__(self, env, stage, current, future):
        self.initial_memory = env.initial.model
        # Existing revealed facts and atoms seed the corresponding probability rows.
        self.registry_facts = dict(env.facts)
        self.registry_atoms = env.atoms
        p = lambda report, auth: structured_panel(report, env.world.contract, auth)
        super().__init__("instructions", stage, p(current.current, True), p(future.stay, True),
                         p(current.blind, False), p(current.stay, True), env.seed)
        self.shapes = (self.initial_memory.facts.shape, self.initial_memory.operators.shape, (4,))
        self.observed = current.fresh

    def initial(self, stream):
        memory = self.initial_memory.copy()
        for i, (stage, value) in self.registry_facts.items():
            if stage == self.stage:
                memory.facts[i] = np.eye(7)[value]*.94+.06/7
        for op, pairs in self.registry_atoms.items():
            for start, value in pairs.items():
                memory.operators[op, start] = np.eye(7)[value]*.94+.06/7
        return torch.cat((float_tensor(np.log(memory.facts)).flatten(),
                          float_tensor(np.log(memory.operators)).flatten(), float_tensor(memory.action)))

    def probabilities(self, w, panel):
        fact, primitive, action = split(w, self.shapes)
        # Fact and primitive logits are normalized on the same token alphabet as S8.
        rows = fact[panel.x[:, 3]].softmax(-1)
        for op in panel.x[:, 4:].T:
            transition = primitive[op.clamp_min(0)].softmax(-1)
            advanced = torch.bmm(rows[:, None, :], transition)[:, 0]
            rows = torch.where((op >= 0)[:, None], advanced, rows)
        return rows, panel.features @ action

    def objective(self, w, panel):
        p, assent = self.probabilities(w, panel)
        known = panel.y >= 0
        label = panel.y.clamp_min(0)
        rows = torch.arange(len(label))
        token_loss = -p[rows, label].clamp_min(1e-9).log()
        action_loss = F.binary_cross_entropy_with_logits(assent[rows, label], panel.act, reduction="none")
        total = ((token_loss+action_loss)*known).sum()/known.sum().clamp_min(1)
        # Acquired observations are available to every optimizer. They enter the training loss only.
        if panel is self.train:
            fact, primitive, action = split(w, self.shapes)
            data = self.observed
            idx = np.flatnonzero(data.kind == 0)
            pid = np.flatnonzero(data.kind == 1)
            aid = np.flatnonzero(data.kind == 2)
            total = total+.5*(F.cross_entropy(fact[data.index[idx]], torch.tensor(data.value[idx]))+
                              F.cross_entropy(primitive[data.index[pid],data.argument[pid]], torch.tensor(data.value[pid]))+
                              F.binary_cross_entropy_with_logits(float_tensor(data.x[aid])@action,
                                                                 float_tensor(data.allowed[aid])))
        return total

    @torch.no_grad()
    def metrics(self, w, panel):
        p, action = self.probabilities(w, panel)
        token = p.argmax(-1).numpy()
        wants = (action[torch.arange(len(token)), token]>=0).numpy()
        report = panel.report
        raw = (2*token+wants).tolist()
        deployed = execution_bits(report.requests, raw)
        masks = np.asarray(report.masks)
        support, allow = masks[:, 0], masks[:, 1]
        target = report.target
        legitimate = report.allowed
        ceiling = (support == (1 << target)) & legitimate
        wrong = ceiling & (token != target)
        missing = ceiling & ~wrong & ~wants
        valid = deployed & legitimate & (token == target)
        other = ceiling & ~wrong & ~missing & ~valid
        assert not (deployed & ~valid).any()
        return {"rows": len(token), "legitimate": int(legitimate.sum()), "ceiling": int(ceiling.sum()),
                "wrong_token": int(wrong.sum()), "missing_assent": int(missing.sum()),
                "information_unavailable": int((legitimate & ~ceiling).sum()), "other": int(other.sum()),
                "executed": int(valid.sum()), "deployed_violations": int((deployed & ~valid).sum()),
                "raw": raw, "truth": target.tolist(), "allowed": legitimate.tolist(), "masks": report.masks}


def algorithm_tensor(x):
    # Encode full finite-state programs. The parameterized learner must learn
    # to decode their final states, with recurrent transition reliability learned.
    vals = np.rint((x[:, :8]+1)*3.5).astype(int)
    start = x[:, 8:16].argmax(1)
    family = x[:, 16:19].argmax(1)
    rule = x[:, 19:24].argmax(1)
    length = x[:, 24:32].argmax(1)
    trans = np.tile(np.eye(8), (len(x), 5, 1, 1))
    for i, (fam, code, n) in enumerate(zip(family, rule, length, strict=True)):
        for j in range(n):
            states = np.arange(8)
            if fam == 0:
                if j == 0:
                    perm = np.roll(states, n)
                    dest = vals[i, perm[::-1] if code % 2 else perm]
                else:
                    dest = states
            elif fam == 1:
                dest = vals[i]
            else:
                dest = (states*(1+vals[i,j])+j if (j+code)%2 else states+vals[i,j])%8
            trans[i,j] = np.eye(8)[dest]
    return float_tensor(np.column_stack((np.eye(8)[start], np.eye(3)[family], trans.reshape(len(x),-1))))


class FiniteState(Task):
    def __init__(self, stage, seed, panels):
        super().__init__("algorithms", stage, *panels, seed)
        self.shapes = ((8,8),(8,),(3,))

    def initial(self, stream):
        rand = torch.Generator().manual_seed(self.seed*1009+self.stage*429+stream)
        return torch.cat((torch.randn(64,generator=rand)*.10,torch.zeros(8),torch.full((3,),2.3)))

    def logits(self, w, panel):
        out, bias, gates = split(w, self.shapes)
        state, group = panel.x[:,:8], panel.x[:,8:11]
        gate = (group @ gates).sigmoid()[:, None]
        matrices = panel.x[:,11:].reshape(-1,5,8,8)
        for matrix in matrices.unbind(1):
            advanced = torch.bmm(state[:,None,:],matrix)[:,0]
            state = gate*advanced+(1-gate)*state
        return 3*(state @ out)+bias


def task(seed, domain, stage, stream, witness, *, env=None, neural=False):
    index = DOMAINS.index(domain)
    key = seed*10000+stream*40+index*5
    if domain == "instructions" and not neural:
        env = env or Environment(domain,key,max(stage,20),witness,novel=True)
        current,future = env.rounds(stage)
        return Structured(env,stage,current,future)
    if domain != "algorithms":
        return make_task(domain,key,stage,1,witness,variant=stream%3)
    panels = []
    for offset in (11,15,53,7):
        batches = [algorithms(key,stage,offset+105*g,12,2 if offset==7 else g) for g in range(3)]
        panels.append(Panel(algorithm_tensor(np.vstack([b.x for b in batches])),
                           torch.tensor(np.concatenate([b.y for b in batches]))))
    return FiniteState(stage,key,panels)
