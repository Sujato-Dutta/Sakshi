"""Rank-revealing edits and equivariant coordinate fields for S11."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from s9_optimizer import History,SIZES,adam_step,blocks,neural_step
from s10_core import MARGIN,RADIUS,actual,normalized,outer,proposal,radius_bound


def rank_basis(columns,rtol=1.e-6):
    """Ordered, twice-reorthogonalized Gram-Schmidt on normalized directions."""
    kept=[]
    for col in columns.T.double():
        length=col.norm()
        if length<=1e-14:
            continue
        residue=col/length
        for _ in range(2):
            for q in kept:
                residue=residue-(q@residue)*q
        if residue.norm()>rtol:
            kept.append(residue/residue.norm())
    return torch.stack(kept,dim=1).to(columns.dtype) if kept else columns[:,:0]


def solve(v,normal,radius=RADIUS,slack=MARGIN,metric=None):
    """Maximize v·d - metric/2 ||d||² on a ball and one halfspace."""
    if not float(v.norm()) or radius<=0:
        return torch.zeros_like(v)
    unconstrained_radius=radius if metric is None else min(radius,float(v.norm())/metric)
    free=normalized(v)*unconstrained_radius
    n=normal.norm()
    if not float(n) or float(normal@free)<=slack:
        return free
    axis=normal/n
    cap=min(radius,slack/float(n))
    tangent=v-(v@axis)*axis
    available=math.sqrt(max(0.,radius**2-cap**2))
    if metric is not None:
        available=min(available,float(tangent.norm())/metric)
    return cap*axis+available*normalized(tangent)


def verify_edit(target,d,panel,baseline,ledger):
    for backtrack in range(4):
        applied=d*(.5**backtrack)
        q,_=actual(target+applied,panel,ledger,steps=5)
        ledger["protected_checks"]+=1
        if float(q[-1])>=baseline-MARGIN-1.e-7:
            return applied,float(q[-1])-baseline,backtrack
    return torch.zeros_like(d),0.,4


def features(target,g,quality,normal,history):
    rms=lambda vector: (vector.square().mean()+1e-12).sqrt()
    def shaped(vector):
        return (vector/rms(vector)).tanh()
    base=[shaped(g),shaped(target),shaped(normal),g.sign(),(g.square()/(rms(g)**2)).log1p(),
          torch.full_like(g,float(quality.tanh()))]
    for index in (0,1):
        base.append(torch.cat([torch.full_like(chunk,float((chunk.square().mean()+1e-12).sqrt().log1p()))
                               for chunk in (target if index==0 else g).split(SIZES)]))
    state=torch.stack(base,dim=1)
    if history is None:
        return state
    hist_grad,hist_square,hist_edit,hist_returns=history
    hist=[shaped(hist_grad),hist_square.log1p(),shaped(hist_edit),
          *(torch.full_like(g,float(torch.tanh(s))) for s in hist_returns)]
    return torch.column_stack((state,*hist))


class Ridge:
    def __init__(self,dim):
        self.gram=torch.eye(dim,dtype=torch.float64)*.05
        self.target=torch.zeros(dim,dtype=torch.float64)

    def update(self,x,y):
        x,y=x.double(),y.double()
        y=y/y.square().mean().sqrt().clamp_min(1.e-10)
        self.gram=self.gram+x.T@x/len(y)
        self.target=self.target+x.T@y/len(y)

    def predict(self,x):
        return x@torch.linalg.solve(self.gram,self.target).float()


class Field(nn.Module):
    def __init__(self,dim,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(dim,12),nn.Tanh(),nn.Linear(12,1))
        self.memory=History.reset(self.weights())
        self.adam=torch.optim.AdamW(self.parameters(),lr=.015)

    def weights(self):
        return torch.cat([p.detach().flatten() for p in self.parameters()])

    def forward(self,x):
        # The same map is used for every coordinate. Block moments in x are invariant.
        return self.net(x).flatten()

    def train_on(self,x,y,editor,ledger,hold=None):
        self.zero_grad()
        pred=self(x)
        loss=-(normalized(pred)*normalized(y)).sum()
        loss.backward()
        ledger["field_gradients"]+=1
        if editor is None:
            self.adam.step()
            return True
        old=self.weights()
        g=torch.cat([p.grad.flatten() for p in self.parameters()])
        step,new_mem=neural_step(editor,old,g,self.memory,loss.detach(),old.new_zeros(()),
                                 blocks(tuple(p.shape for p in self.parameters())))
        step=radius_bound(step.detach(),.08)
        with torch.no_grad():
            hx,hy=hold
            q0=float(normalized(self(hx))@normalized(hy))
            nn.utils.vector_to_parameters(old+step,self.parameters())
            q1=float(normalized(self(hx))@normalized(hy))
            ledger["field_promotion"]+=2
            if q1<q0-1.e-6:
                nn.utils.vector_to_parameters(old,self.parameters())
                return False
        self.memory=new_mem.detach()
        return True


def learned_gradient(target,g,q,editor,ledger):
    return proposal(editor,target,g,q,ledger)


def adam_gradient(target,g,q):
    return adam_step(target,-g,History.reset(target),-q,lr=.015)[0]


def census(target,panel,protected,ledger,steps=5):
    q,w=outer(target,protected,ledger)
    before,_=actual(target,panel,ledger,steps=steps)
    return float(q),-w,before


def compare(target,v,oracle,normal,protected,baseline,recipient,before,ledger,basis=None,penalty=True,steps=5,
            radius=RADIUS):
    coords=v if basis is None else basis.T@v
    constraint=normal if basis is None else basis.T@normal
    ceiling=oracle if basis is None else basis.T@oracle
    metric=max(1.e-6,float(coords.norm())*.5/radius) if penalty else None
    d=solve(coords,constraint,radius=radius,metric=metric)
    optimal=solve(ceiling,constraint)
    if basis is not None:
        d=basis@d
        optimal=basis@optimal
    applied,drift,backtracks=verify_edit(target,d,protected,baseline,ledger)
    after,_=actual(target+applied,recipient,ledger,steps=steps)
    return {"gain":(after-before).tolist(),"first":float(oracle@applied),
            "oracle":float(oracle@optimal),"oracle_unconstrained":float(ceiling.norm())*RADIUS,
            "cosine":float(normalized(applied)@normalized(oracle)),
            "norm":float(applied.norm()),"protected_change":drift,"backtracks":backtracks}
