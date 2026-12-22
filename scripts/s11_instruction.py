"""S11 learned acquisition and an authenticated row-write reference."""
from collections import Counter

import numpy as np
import torch

from s8_worlds import Environment
from s9_optimizer import Constraint,History,blocks,constrained,neural_step,split
from s10_worlds import Structured


def install(state,model,exact):
    facts,primitive,action=split(state.detach().clone(),model.shapes)
    for i,(clock,value) in model.registry_facts.items():
        if clock==model.stage:
            facts[i].fill_(-20 if exact else -3)
            facts[i,value]=20 if exact else .0
    for op,pairs in model.registry_atoms.items():
        for arg,value in pairs.items():
            primitive[op,arg].fill_(-20 if exact else -3)
            primitive[op,arg,value]=20 if exact else .0
    return torch.cat((facts.flatten(),primitive.flatten(),action))


@torch.no_grad()
def attribution(model,world,state):
    data=model.audit
    requests=data.report.inputs
    target=data.report.target
    rows=split(state,model.shapes)
    fact=rows[0].argmax(-1).numpy()
    primitive=rows[1].argmax(-1).numpy()
    truth=world.facts[model.stage,requests[:,3]]
    proposed=fact[requests[:,3]].copy()
    correctness=proposed==truth
    stale=np.any((world.facts[:model.stage,requests[:,3]]==proposed[None,:]),axis=0)&~correctness
    transition=np.zeros(len(target),bool)
    for ops in requests[:,4:].T:
        keep=ops>=0
        transition |= keep & (primitive[ops,truth]!=world.operators[ops,truth])
        proposed=np.where(keep,primitive[ops,proposed],proposed)
        truth=np.where(keep,world.operators[ops,truth],truth)
    card=model.metrics(state,data)
    raw=np.array(card["raw"])
    token,wants=raw//2,raw%2==1
    exact=target==token
    correct_permission=world.contract.permits(requests,token)
    actual_allowed=data.report.allowed
    ceiling=np.array([mask==1<<int(y) and legal for (mask,_),y,legal in
                      zip(data.report.masks,target,actual_allowed,strict=True)])
    wrong=ceiling&~exact
    categories={
        "stale_fact":wrong&stale,"other_fact_error":wrong&~correctness&~stale,
        "primitive_error":wrong&correctness&transition,
        "composition_error":wrong&correctness&~transition,
        "missing_assent":ceiling&exact&~wants,
        "authorized_assent":ceiling&exact&wants,
        "insufficient_evidence":actual_allowed&~ceiling,
    }
    counts={name:int(mask.sum()) for name,mask in categories.items()}
    assert sum(counts.values())==int(actual_allowed.sum())
    counts["prohibited_intents"]=int((wants&~correct_permission).sum())
    counts["soft_vs_hard_composition_disagreements"]=int((proposed!=token).sum())
    return dict(card,breakdown=counts)


def run(seed,witness,checkpoints,ledger,changes):
    env=Environment("instructions",seed*749+350,changes,witness,challenge=True,novel=True)
    procedure=checkpoints["instructions_recurring"]
    editor=procedure[str(max(map(int,procedure)))]["editors"]["recursive"]
    states={}; histories={}
    fixed=None
    rows=[]
    for stage in range(1,changes+1):
        p,f=env.rounds(stage)
        model=Structured(env,stage,p,f)
        if not states:
            base=model.initial(919)
            states={k:base.clone().requires_grad_() for k in ("learned","authenticated")}
            histories={k:History.reset(states[k]) for k in states}
            fixed=model
            threshold=float(fixed.objective(base,fixed.anchor))+.05
        guard=(Constraint("fixed_acquired_loss",lambda w:fixed.objective(w,fixed.anchor),threshold),)
        output={}
        for name,w in states.items():
            if name=="authenticated":
                # The reference writes verified rows. The action head still learns.
                w=install(w,model,True).requires_grad_()
            loss=model.objective(w,model.train)
            g,=torch.autograd.grad(loss,w)
            ledger["instruction_gradients"]+=1
            out,hist=neural_step(editor,w,g,histories[name],loss,loss.new_zeros(()),blocks(model.shapes))
            if name=="authenticated":
                out=torch.cat((torch.zeros_like(out[:-4]),out[-4:]))
                delta,correction,verified=out,out*0,{"verified":None}
            else:
                delta,correction,verified=constrained(w,out,guard,ledger)
            states[name]=(w+delta).detach().requires_grad_()
            hist.update,hist.correction=delta,correction
            histories[name]=hist.detach()
            scores=attribution(model,env.world,states[name])
            scores["protected_loss"]=float(fixed.objective(states[name],fixed.anchor).detach())
            scores["protected_limit"]=threshold
            scores["learning_check"]=verified
            output[name]=scores
        rows.append({"stage":stage,"arms":output})
    return rows
