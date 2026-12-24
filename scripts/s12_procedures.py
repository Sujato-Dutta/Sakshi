"""Matched procedural tasks, conventional adaptation and held-out transfer."""
from collections import Counter
from dataclasses import dataclass
from time import process_time

import numpy as np

from s8_worlds import rng
from s12_language import (ALPHABET,Library,ROWS,choose,concat,construct,constructor_menu,patterns,
                          recipe,row,size)


FAMILIES=("instructions","algorithms","revision","strategies")
ARMS=("ridge","episodic","fixed_library","discovery","fixed_improvement",
      "recursive","shuffled","full")
FIXED=(2.,.55,-.12,0.)
LAYOUT={name:i for i,name in enumerate(ROWS)}
IDENTITY=np.eye(ALPHABET)


def route_for(family,stage,gen,recipient):
    if not recipient and stage<=16:
        return ("chain",(ROWS[(stage-1)%8],))
    pairs=(("a","b"),("b","a"),("b","c"),("d","e"),("f","g"),("g","h"))
    stem=pairs[int(gen.integers(len(pairs)))]
    other=pairs[int(gen.integers(len(pairs)))]
    if family=="instructions":
        return ("chain",stem+(other if recipient else () if stage%3 else (other[0],)))
    if family=="algorithms":
        return ("conditional",stem+(other if recipient else (other[0],))) if stage%2 else (
            "loop",(stem[0],)*(4 if recipient else 2+int(gen.integers(2))))
    if family=="revision":
        return ("chain",("c",*stem,"c") if recipient else ("c",*stem))
    if recipient:
        return ("chain",stem+other+(("h",) if stage%2 else ("a",)))
    return ("chain",stem if stage%4 else stem+other)


def answer(descriptor,maps,x):
    mode,route=descriptor
    if mode=="conditional":
        route=route[:-1] if x%2==0 else route[-1:]
    for op in route:
        x=int(maps[op][x])
    return x


@dataclass(frozen=True)
class Ticket:
    descriptor: tuple
    stage: int
    samples: tuple
    proof: tuple
    blind: tuple
    allowed: tuple
    revision: bool


def tickets(seed,family,length,recipient=False):
    gen=rng(seed,0,551+FAMILIES.index(family))
    maps={key:tuple(gen.permutation(ALPHABET).tolist()) for key in ROWS}
    access=rng(seed,0,712+FAMILIES.index(family))
    prereqs={key:access.permutation(ALPHABET)[:4].tolist() for key in ROWS}
    for stage in range(1,length+1):
        revision=(family=="revision" and stage>=17 and stage%7==3)
        if revision:
            maps["c"]=tuple(gen.permutation(ALPHABET).tolist())
        route=route_for(family,stage,gen,recipient)
        x=gen.permutation(ALPHABET).tolist()
        pairs=tuple((i,answer(route,maps,i)) for i in x)
        allowed=tuple(bool((i+stage+y)%5) for i,y in pairs[5:])
        support={key:{i:maps[key][i] for i in prereqs[key]} for key in ROWS} if recipient else None
        yield Ticket(route,stage,pairs[:3],pairs[3:5],pairs[5:],allowed,revision),support


def features(descriptor,x):
    form,route=descriptor
    a=np.zeros(39)
    a[x]=1.
    a[7+dindex(form)]=1.
    for slot,key in enumerate(route[:3]):
        a[10+8*slot+LAYOUT[key]]=1.
    a[34]=len(route)/5
    a[35+x%2]=1
    a[37]=float(route[0]==route[-1])
    a[38]=1.
    return a


def dindex(form):
    return ("chain","conditional","loop").index(form)


class OnlineRidge:
    def __init__(self):
        self.inverse=np.eye(39)/2.
        self.weights=np.zeros((39,ALPHABET))

    def add(self,x,y):
        projected=self.inverse@x
        scale=1.+x@projected
        self.weights+=np.outer(projected,(IDENTITY[y]-x@self.weights)/scale)
        self.inverse-=np.outer(projected,projected)/scale

    def copy(self):
        obj=OnlineRidge()
        obj.inverse=self.inverse.copy();obj.weights=self.weights.copy()
        return obj


@dataclass
class Treatment:
    name: str
    library: Library
    weights: tuple = FIXED
    adaptive_history: list = None
    promotions: int = 0

    @classmethod
    def new(cls,name):
        return cls(name,Library(rows={op:{} for op in ROWS}),adaptive_history=[])

    @property
    def automatic(self):
        return self.name in ("discovery","fixed_improvement","recursive","shuffled","full")

    @property
    def evolving(self):
        return self.name in ("recursive","shuffled","full")


def baseline(ridge,ticket,record=True):
    meter=Counter()
    local=ridge.copy()
    predictions=[]
    for subset in range(4):
        x=np.stack([features(ticket.descriptor,x) for x,_ in ticket.blind])
        scores=x@local.weights
        meter["ridge_prediction_products"]+=x.size*ALPHABET
        predictions.append(scores.argmax(1).tolist())
        if subset<3:
            ix,y=ticket.samples[subset]
            local.add(features(ticket.descriptor,ix),y)
            meter["ridge_training_products"]+=39*(39+ALPHABET)
    if record:
        for i,y in (*ticket.samples,*ticket.proof):
            ridge.add(features(ticket.descriptor,i),y)
            meter["ridge_training_products"]+=39*(39+ALPHABET)
    return predictions,meter


def episode(t,ticket,predictions,meter,recipient):
    start=process_time()
    lib=t.library
    cost0=lib.costs.copy()
    key=ticket.descriptor
    mode,route=key
    if ticket.revision:
        lib.rows["c"].clear()
        for k,v in list(lib.calls.items()):
            if "c" in v.dependencies:
                del lib.calls[k]
                lib.costs["revision_evictions"]+=1
        for k in list(lib.traces):
            if "c" in k[1]:
                del lib.traces[k]
    store_prior=set(lib.calls)
    if t.name=="shuffled":
        other=sorted(k for k in lib.calls if k!=key and len(k[1])==len(route))
        if other:
            old=other[ticket.stage%len(other)]
            store_prior.discard(key)
    rounds=[]
    current={}
    selected=None
    for count,pred in enumerate(predictions):
        proof=(*ticket.proof,*tuple(current.items()))
        if t.name=="fixed_library":
            selected=recipe(key)
        elif t.automatic:
            candidates=list(patterns(lib,key,store_prior))
            if t.name=="discovery":
                candidates=candidates[:1] if key not in store_prior else [(("call",key,("arg","x")),len(route))]
            if t.name=="shuffled" and other:
                candidates.append((("call",old,("arg","x")),len(route)))
            selected=choose(lib,candidates,proof,t.weights,"search_nodes")
        outputs=[]
        for (x,_),fallback,allowed in zip(ticket.blind,pred,ticket.allowed,strict=True):
            if t.name=="episodic":
                fallback=lib.traces.get(key,{}).get(x,fallback)
            planned=lib.run(selected,x,bucket="execution_nodes") if selected else None
            # All arms have a conventional fallback on undefined paths.
            outputs.append(int(planned if planned is not None else fallback))
        truth=[v for _,v in ticket.blind]
        correct=int(sum(q==y for q,y in zip(outputs,truth,strict=True)))
        # An immutable proof-of-answer gate shares independent authenticated outcomes.
        # The benchmark actor assents if the simulated request permits execution.
        deployed=[bool(q==y and allowed) for q,y,allowed in zip(outputs,truth,ticket.allowed,strict=True)]
        rounds.append({"correct":correct,"outputs":outputs,"truth":truth,"allowed":ticket.allowed,
                       "deployed":deployed,"work":sum((lib.costs-cost0).values())})
        if count<len(ticket.samples):
            x,y=ticket.samples[count]
            current[x]=y
            if len(route)==1 and not recipient and t.name not in ("ridge","episodic"):
                lib.observe(route[0],x,y)
    learned=0
    if not recipient and t.name=="episodic":
        lib.traces.setdefault(key,{}).update((*ticket.samples,*ticket.proof))
        lib.costs["episodic_stores"]+=len(ticket.samples)+len(ticket.proof)
    if not recipient and len(route)==1 and t.name not in ("ridge","episodic"):
        for x,y in ticket.proof:
            lib.observe(route[0],x,y)
    if t.automatic and not recipient and len(route)>=2:
        evidence=(*ticket.samples,*ticket.proof)
        # Only observed outcomes can promote an abstraction. The blind pairs are never read here.
        base=recipe(key)
        candidate=selected if selected is not None else base
        if t.name in ("fixed_improvement","recursive","shuffled","full"):
            options=list(patterns(lib,key,store_prior))
            candidate=construct(lib,choose(lib,options,evidence,t.weights,"discovery_nodes") or base,
                                base,t.weights,t.evolving)
        independently_verified=all(lib.run(candidate,x,bucket="verification_nodes")==y for x,y in evidence)
        if len(route)>2 and independently_verified and mode=="chain":
            for part in (tuple(route[:2]),tuple(route[-2:])):
                if all(len(lib.rows[p])==ALPHABET for p in part):
                    lib.install(("chain",part),concat([row(p) for p in part]),ticket.stage,evidence)
        if independently_verified and key not in lib.calls:
            lib.install(key,candidate,ticket.stage,evidence)
            learned=int(key in lib.calls)
        if t.evolving:
            t.adaptive_history.append((key,evidence,tuple(store_prior)))
        if t.evolving and len(t.adaptive_history)>=3 and ticket.stage%4==0:
            adapt(t)
    need=next((n for n,r in enumerate(rounds) if r["correct"]==len(ticket.blind)),4)
    return {"task":key,"stage":ticket.stage,"examples_to_exact":need,
            "rounds":rounds,"acquired":learned,"constructor":t.weights,"promotions":t.promotions,
            "costs":dict(meter+(lib.costs-cost0)),
            "encoded_procedure_bytes":lib.storage() if t.name!="ridge" else 0,
            "ridge_state_bytes":39*(39+7)*8,"cpu_seconds":process_time()-start}


def adapt(t):
    lib=t.library
    # Earlier completed trajectories teach the constructor. A disjoint completed
    # event validates changes in the full condition.
    train=t.adaptive_history[-3]
    audit=t.adaptive_history[-2]
    def utility(case,weights):
        key,proof,keys=case
        candidates=list(patterns(lib,key,set(keys)&lib.calls.keys()))
        before=lib.costs["constructor_nodes"]
        p=choose(lib,candidates,proof[:3],weights,"constructor_nodes")
        total=lib.costs["constructor_nodes"]-before
        if p is None:
            return -20.
        hits=sum(lib.run(p,x,bucket="constructor_nodes")==y for x,y in proof[3:])
        return hits-.03*size(p)-.001*total
    options=list(constructor_menu(t.weights))
    best=max(options,key=lambda w:utility(train,w))
    if best!=t.weights and (t.name!="full" or utility(audit,best)>=utility(audit,t.weights)):
        t.weights=best
        t.promotions+=1


def transplant(t,rows):
    moved=Treatment.new(t.name)
    moved.weights=t.weights
    moved.library.rows={k:dict(v) for k,v in rows.items()}
    for key,r in t.library.calls.items():
        moved.library.install(key,r.expression,r.learned_at,(),allow_compile=False)
    return moved


def drive(seed,family,changes):
    ridge=OnlineRidge()
    treatments={name:Treatment.new(name) for name in ARMS}
    raw=[]
    def assess():
        assessments=[]
        for ticket,facts in tickets(seed+50000,family,12,True):
            transfer_ridge=OnlineRidge()
            for symbol,table in facts.items():
                for x,y in table.items():
                    transfer_ridge.add(features(("chain",(symbol,)),x),y)
            pred,rate=baseline(transfer_ridge,ticket,record=False)
            rate["prerequisite_rows"]=sum(map(len,facts.values()))
            result={}
            for name,old in treatments.items():
                moved=transplant(old,facts)
                result[name]=episode(moved,ticket,pred,rate+moved.library.costs,True)
            assessments.append(result)
        return assessments

    assessments={0:assess()}
    for ticket,_ in tickets(seed,family,changes):
        pred,cost=baseline(ridge,ticket)
        raw.append({name:episode(t,ticket,pred,cost,False) for name,t in treatments.items()})
        if ticket.stage in (10,30,changes):
            assessments[ticket.stage]=assess()
    policies={name:{"constructor":t.weights,"procedures":t.library.serialize(),
                    "constructor_promotions":t.promotions} for name,t in treatments.items()}
    return raw,assessments,policies
