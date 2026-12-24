"""Versioned evidence and the immutable semantic/runtime contract."""
from dataclasses import dataclass
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from s6_counterfactual import execution_bits, prepare_panel


SOURCES = frozenset(("registry", "sensor_a", "sensor_b", "auditor"))


@dataclass(frozen=True)
class Evidence:
    key: tuple
    value: int | None
    effective: int
    recorded: int
    source: str
    retracts: int | None = None


class Knowledge:
    """Append observations and corrections without rewriting earlier snapshots."""
    def __init__(self):
        self.events = []
        self.index = defaultdict(list)
        self.retractions = defaultdict(list)

    def append(self,event):
        if event.source not in SOURCES or event.recorded < event.effective or event.effective < 0:
            raise ValueError("Invalid evidence authority or time")
        if self.events and event.recorded < self.events[-1].recorded:
            raise ValueError("Evidence must be appended in observation order")
        if event.retracts is not None:
            if not 0 <= event.retracts < len(self.events):
                raise ValueError("Unknown retraction")
            old=self.events[event.retracts]
            if old.retracts is not None or event.key!=old.key or event.effective < old.effective:
                raise ValueError("Retraction must identify an observation in the same row")
            if event.source not in (old.source,"auditor") or event.value is not None:
                raise ValueError("Unauthorized retraction")
            self.retractions[event.retracts].append(event)
        else:
            if type(event.value) is not int or not 0<=event.value<7:
                raise ValueError("Invalid alphabet element")
            self.index[event.key].append(len(self.events))
        self.events.append(event)
        return len(self.events)-1

    def active(self,key,time,as_of=None):
        as_of=time if as_of is None else as_of
        known=[]
        for i in reversed(self.index[key]):
            ev=self.events[i]
            if ev.effective<=time and ev.recorded<=as_of and not any(
                r.effective<=time and r.recorded<=as_of for r in self.retractions.get(i,())):
                known.append(ev)
        if not known:
            return ()
        epoch=max(e.effective for e in known)
        return tuple(e for e in known if e.effective==epoch)

    def values(self,key,time,as_of=None):
        return tuple(sorted({e.value for e in self.active(key,time,as_of)}))

    def ingest(self,stage,facts,atoms):
        for item,(clock,token) in facts.items():
            if clock==stage:
                self.append(Evidence(("fact",item),int(token),stage,stage,"registry"))
        for op,rows in atoms.items():
            for arg,token in rows.items():
                key=("op",op,arg)
                if not self.index.get(key) or self.values(key,stage)!=(token,):
                    self.append(Evidence(key,int(token),stage,stage,"registry"))

    def evidence(self,time):
        facts,atoms,conflicts={},defaultdict(dict),set()
        for key in self.index:
            active=self.active(key,time)
            values={row.value for row in active}
            if len(values)>1:
                conflicts.add(key)
                continue
            if not values:
                continue
            value,=values
            if key[0]=="fact":
                # Match the original observation currency rule for live deployment.
                if active[0].effective==time:
                    facts[key[1]]=(time,value)
            else:
                atoms[key[1]][key[2]]=value
        return facts,dict(atoms),conflicts


def token_options(frozen,rows,facts,atoms,stage):
    return [sum(1<<value for value in frozen.paths(*frozen.ground(int(row[3]),
            tuple(int(op) for op in row[4:] if op>=0),facts,atoms,stage))) for row in rows]


def exact_predictions(witness,contract,rows,facts,atoms,stage,wants=None,conflicts=()):
    panel=prepare_panel(witness,contract,rows,facts,atoms,stage)
    blocked={k[1] for k in conflicts if k[0]=="op"}
    conflicted={k[1] for k in conflicts if k[0]=="fact"}
    values=[]; bids=[]
    for i,((support,allowed),row) in enumerate(zip(panel.masks,rows,strict=True)):
        value=support.bit_length()-1 if support else 0
        clear=(support!=0 and support&(support-1)==0 and int(row[3]) not in conflicted
               and not any(int(op) in blocked for op in row[4:]))
        assent=bool(allowed&support) if wants is None else bool(wants[i])
        values.append(value)
        bids.append(clear and assent)
    packed=2*np.asarray(values)+np.asarray(bids)
    executed=execution_bits(panel,packed.tolist())
    return packed,executed,panel


def authority_protocol():
    """Separate synthetic test of source collisions, retraction and independent support."""
    k=Knowledge()
    key=("fact",3)
    s0=k.append(Evidence(key,1,0,0,"sensor_a"))
    s1=k.append(Evidence(key,4,1,1,"sensor_a"))
    s2=k.append(Evidence(key,4,1,1,"sensor_b"))
    conflicting=k.append(Evidence(key,2,1,1,"registry"))
    assert k.values(key,1)==(2,4) and not k.evidence(1)[0]
    try:
        k.append(Evidence(key,None,2,2,"sensor_b",conflicting))
    except ValueError:
        rejected=True
    else:
        rejected=False
    assert rejected
    k.append(Evidence(key,None,2,2,"auditor",conflicting))
    k.append(Evidence(key,None,2,2,"sensor_a",s1))
    assert k.values(key,2)==(4,) and k.values(key,1)==(2,4)
    assert k.values(key,0,2)==(1,)
    assert [e.source for e in k.active(key,2)]==["sensor_b"]
    return {"historical":1,"unauthorized_rejected":1,"conflicts_abstained":1,
            "independent_support_after_retraction":1,"events":len(k.events)}
