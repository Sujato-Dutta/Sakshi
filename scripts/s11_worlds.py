"""S11 task tickets. A context fixes the distribution, a draw fixes its samples."""
from dataclasses import dataclass

import numpy as np
import torch

from s8_worlds import Environment, algorithms, rng
from s9_worlds import Panel, Task, float_tensor
from s10_worlds import DOMAINS, FiniteState, Structured, algorithm_tensor


@dataclass(frozen=True)
class Ticket:
    key: int
    regime: int
    last: int
    skill: int
    combination: int

    @classmethod
    def for_stage(cls, seed, stage, mode):
        if mode == "iid":
            return cls(seed*500+stage, 0, 0, 0, 0)
        order = rng(seed,0,620).permutation(4)
        period = (stage//3) % len(order)
        shift = 2 if mode == "transfer" else 1
        regime = int(order[period])
        last = int(order[(period-shift) % len(order)])
        skill = int(order[(period-2*shift) % len(order)])
        return cls(seed*500,regime,last,skill,3 if mode=="transfer" else 1)


def task(ticket, domain, draw, witness):
    n = 18
    random = rng(ticket.key,draw,943)
    key = ticket.key*32+draw
    if domain=="instructions":
        stage = 1+2*ticket.regime+(ticket.combination>1)
        env = Environment(domain,ticket.key,20,witness,novel=True)
        # Change the observation stream while keeping the world and revision fixed.
        env.seed=key
        first,second=env.rounds(stage)
        return Structured(env,stage,first,second)
    generator=rng(ticket.key,0,563)
    if domain=="classification":
        centers=generator.normal(size=(8,16))
        perm=generator.permutation(16)
        permutation=np.roll(perm,2*ticket.regime+ticket.last)
        def batch(mode):
            labels=random.integers(0,8,n)
            x=centers[labels]+random.normal(0,.55,(n,16))
            x=x[:,permutation]
            x[:,:8]*=(-1 if ticket.skill%2 else 1)
            if mode!=3:
                x[:,8:]+= .18*ticket.combination*(labels%2)[:,None]
            return Panel(float_tensor(x),torch.tensor(labels))
        panels=[batch(k) for k in range(4)]
    elif domain=="regression":
        weights=generator.normal(0,.6,12)
        weights=np.roll(weights,ticket.skill)
        weights[:5]*=(-1 if ticket.last%2 else 1)
        scales=np.geomspace(1,np.exp(-.8-.65*ticket.regime),12)
        def batch():
            x=random.normal(size=(n,12))*scales
            x*=random.random(x.shape)>(.15*ticket.last)
            y=x@weights+random.normal(0,.05+.02*ticket.combination,n)
            return Panel(float_tensor(x),float_tensor(y))
        panels=[batch() for _ in range(4)]
    else:
        panels=[]
        for k in range(4):
            group=2 if k==3 else ticket.last%3
            stage=1+3*ticket.regime+ticket.combination
            x=algorithms(key,stage,701+k,n,group)
            rng_order=random.permutation(8)
            inverse=np.argsort(rng_order)
            z=algorithm_tensor(x.x).numpy()
            state=z[:,:8][:,inverse]
            matrices=z[:,11:].reshape(n,5,8,8)[:,:,inverse,:][:,:,:,inverse]
            panels.append(Panel(float_tensor(np.column_stack((state,z[:,8:11],matrices.reshape(n,-1)))),
                                torch.tensor(rng_order[x.y])))
        return FiniteState(ticket.regime+1,key,panels)
    return Task(domain,ticket.regime+1,*panels,key)
