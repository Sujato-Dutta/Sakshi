"""Run the paired S11 directional-field experiment for one archived seed."""
from argparse import ArgumentParser
from collections import Counter,deque
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from sakshi_s5 import load_supplied
from sakshi_s9 import SEEDS,dump
from sakshi_s10 import learn_target,stream
from s5_evidence import GroundedWitness
from s9_optimizer import History,SIZES,adam_step,neural_step
from s10_core import actual,normalized,outer,proposal,radius_bound
from s10_worlds import DOMAINS
from s11_crossfit import design
from s11_fields import Field,Ridge,adam_gradient,census,compare,features,rank_basis
from s11_worlds import Ticket,task


MODES=("iid","recurring")
AGES=(0,10,30,50)
ARMS=("adamw","learned","constant","ridge","neural","history","recursive","shuffled","privileged")
AUDIT_ARMS=("constant","observed","adamw","ridge","history","privileged")


def archive_audit(seed,dom,witness,archive,fit,ledger,smoke):
    targets=learn_target(seed,dom,witness,ledger,47)
    x,xh=design(archive[dom],archive[f"{dom}_future_a"])
    fixed=torch.from_numpy(fit[dom+"_constant"]).float()
    rows=[]
    for i in range(1 if smoke else len(x)):
        age=AGES[i//3]
        target=targets[i%3]
        common=torch.from_numpy(x[i]).float()
        g,normal=common[:,0],common[:,4]
        calibration=torch.from_numpy(archive[f"{dom}_future_a"][i])
        archived=torch.from_numpy(archive[f"{dom}_future_b"][i])
        observed_q=common[0,5]
        prev=torch.from_numpy(xh[i,:,6]).float()
        b=rank_basis(torch.column_stack((g,prev,g/(g.square()+1e-6).sqrt(),common[:,3]-adam_gradient(target,g,observed_q))))
        vectors=(fixed,g,adam_gradient(target,g,observed_q),
                 torch.from_numpy(x[i]@fit[dom+"_state"]).float(),
                 torch.from_numpy(xh[i]@fit[dom+"_history"]).float(),calibration)
        ticket=Ticket.for_stage(seed+410+7*(i%3),age+1,"recurring")
        protected=task(ticket,dom,13,witness)
        base,_=actual(target,protected,ledger,steps=5)
        recipient=stream(seed,dom,age+1,170+i%3,witness)
        before,_=actual(target,recipient,ledger,steps=5)
        _,check_a=outer(target,task(ticket,dom,14,witness),ledger)
        _,check_b=outer(target,task(ticket,dom,15,witness),ledger)
        predictions={}
        for name,v in zip(AUDIT_ARMS,vectors,strict=True):
            first=float(archived@normalized(v))*.13
            predictions[name]={"unconstrained_first":first,"full":compare(target,v,archived,normal,protected,
                         float(base[-1]),recipient,before,ledger,penalty=False),
                        "span":compare(target,v,archived,normal,protected,float(base[-1]),recipient,
                                       before,ledger,b,penalty=False)}
        rows.append({"age":age,"level":i%3,"rank":b.shape[1],"same_distribution_dot":float(check_a@check_b),
                     "same_distribution_norm":float(check_b.norm()),"archived_oracle":float(archived.norm())*.13,
                     "edits":predictions})
    return rows


def create_tracks(editor,seed):
    return {"editors":{name:editor.clone() for name in ("learned","recursive","shuffled")},
            "optimizer_state":{name:History.reset(editor) for name in ("learned","recursive","shuffled")},
            "ridge":Ridge(14),"fields":{name:Field(8 if name=="neural" else 14,seed)
                                      for name in ("neural","history","recursive","shuffled")},
            "mean":torch.zeros_like(editor),"count":0,"adam":None,"history":None,"previous":None}


def predict(track,target,g,q,normal,oracle,ledger):
    h=track["history"]
    if h is None:
        h=(torch.zeros_like(g),torch.zeros_like(g),torch.zeros_like(g),torch.zeros(3))
    xs=features(target,g,q,normal,None)
    xh=features(target,g,q,normal,h)
    adam,_=adam_step(target,-g,History.reset(target) if track["adam"] is None else track["adam"],-q,lr=.015)
    choices={"adamw":adam,"learned":proposal(track["editors"]["learned"],target,g,q,ledger),
             "constant":track["mean"],"ridge":track["ridge"].predict(xh),"privileged":oracle}
    with torch.no_grad():
        choices.update({name:field(xs if name=="neural" else xh) for name,field in track["fields"].items()})
    return choices,xs,xh


def observe(track,target,g,q,features_s,features_h,label,independent,edit,result,ledger):
    # Label and validation gradients become available only after the current actions.
    track["ridge"].update(features_h,label)
    h0=track["history"]
    prior=torch.zeros_like(g) if h0 is None else h0[0]
    square=torch.zeros_like(g) if h0 is None else h0[1]
    history=torch.tensor([result,float(label.norm()),float((normalized(g)@normalized(label)))])
    track["history"]=(.8*prior+.2*g,.8*square+.2*g.square(),edit,history)
    track["count"]+=1
    track["mean"]+=(label-track["mean"])/track["count"]
    _,track["adam"]=adam_step(target,-g,History.reset(target) if track["adam"] is None else track["adam"],-q,lr=.015)
    shuffled=track["previous"] if track["previous"] is not None else label
    track["previous"]=label
    out={}
    for name,field in track["fields"].items():
        out[name]=field.train_on(features_s if name=="neural" else features_h,
            shuffled if name=="shuffled" else label,track["editors"].get(name),ledger,
            hold=(features_h,independent))
    return out


def adapt_editors(track,training,promotion,protected,ledger,reference):
    records={}
    for name,old in track["editors"].items():
        q,g=outer(old,training,ledger)
        state=track["optimizer_state"][name]
        if name=="learned":
            edit,state=adam_step(old,-g,state,-q,lr=.015)
        else:
            edit,state=neural_step(old,old,-g,state,-q,old.new_zeros(()),SIZES)
        edit=radius_bound(edit.detach())
        current,_=actual(old,promotion,ledger,steps=5)
        future,_=actual(old+edit,promotion,ledger,steps=5)
        guard,_=actual(old+edit,protected,ledger,steps=5)
        accept=float(future[-1]-current[-1])>=-1.e-7 and float(guard[-1])>=reference[name]-.025-1e-7
        if accept:
            track["editors"][name]=(old+edit).detach()
            track["optimizer_state"][name]=state.detach()
        records[name]={"accepted":accept,"protected_change":float(guard[-1])-reference[name],
                       "promotion_gain":float(future[-1]-current[-1])}
    return records


def loop(seed,dom,mode,original,witness,ledger,smoke,deadline):
    generation_limit=2 if smoke else 50
    track=create_tracks(original[dom][0]["F_full"],seed+100*DOMAINS.index(dom))
    prototype=learn_target(seed,dom,witness,ledger,49)
    recipients=learn_target(seed+996,dom,witness,ledger,57)
    anchor=task(Ticket.for_stage(seed+701,2,mode),dom,19,witness)
    reference={name:float(actual(v,anchor,ledger,steps=5)[0][-1]) for name,v in track["editors"].items()}
    calibration=Ticket.for_stage(seed+621,4,mode)
    cal_observed,cal_recipient,cal_guard=[task(calibration,dom,i,witness) for i in (53,55,57)]
    cal_target=prototype[0]
    cal_q,cal_g=outer(cal_target,cal_observed,ledger)
    cal_base,cal_normal,cal_before=census(cal_target,cal_recipient,cal_guard,ledger)
    cal_candidate=adam_gradient(cal_target,cal_g,cal_q)
    adam_grid={radius:compare(cal_target,cal_candidate,cal_g,cal_normal,cal_guard,cal_base,
                              cal_recipient,cal_before,ledger,radius=radius)["gain"][-1]
               for radius in (.06,.095,.13)}
    adam_radius=max(adam_grid,key=adam_grid.get)
    checkpoints={}; history=[]; snapshots={}
    pending=deque()
    def assess(age,split_name):
        cards=[]
        for i,t in enumerate(recipients[:1] if smoke else recipients):
            ticket=Ticket.for_stage(seed+868+19*i,9+i,split_name)
            obs,priv,rec,protect=[task(ticket,dom,k,witness) for k in (31,33,35,37)]
            q,g=outer(t,obs,ledger)
            _,future=outer(t,priv,ledger)
            _,evaluation=outer(t,rec,ledger)
            base,normal,before=census(t,rec,protect,ledger,steps=10)
            candidates,_,_=predict(track,t,g,q,normal,future,ledger)
            cards.append({name:compare(t,v,evaluation,normal,protect,base,rec,before,ledger,steps=10,
                                       radius=adam_radius if name=="adamw" else .13)
                          for name,v in candidates.items()})
        return cards
    for gen in range(generation_limit+1):
        if process_time()>deadline:
            raise TimeoutError("Per-seed CPU cap reached")
        if gen in AGES or gen==generation_limit:
            checkpoints[str(gen)]=assess(gen,mode)
            snapshots[str(gen)]={"editors":{k:v.clone() for k,v in track["editors"].items()},
                                  "fields":{name:field.weights() for name,field in track["fields"].items()}}
        if gen==generation_limit:
            break
        target=prototype[gen%len(prototype)]
        ticket=Ticket.for_stage(seed,gen+1,mode)
        future_ticket=Ticket.for_stage(seed,gen+3,mode)
        obs=task(ticket,dom,21,witness)
        # Outcomes arrive two contextual steps after the observed teaching panel.
        train=task(future_ticket,dom,23,witness)
        evaluation=task(future_ticket,dom,25,witness)
        protection=task(ticket,dom,27,witness)
        privileged=task(future_ticket,dom,29,witness)
        q,g=outer(target,obs,ledger)
        _,future_gradient=outer(target,privileged,ledger)
        base,normal,before=census(target,evaluation,protection,ledger)
        directions,xs,xh=predict(track,target,g,q,normal,future_gradient,ledger)
        generation={}
        for arm,v in directions.items():
            time=process_time()
            grad=ledger["learner_gradients"]
            generation[arm]=compare(target,v,future_gradient,normal,protection,base,evaluation,before,ledger,
                                    radius=adam_radius if arm=="adamw" else .13)
            generation[arm].update(cpu=process_time()-time,learner_gradients=ledger["learner_gradients"]-grad)
        # Queue the outcome until its observation time. No field uses future-stage feedback early.
        pending.append((target,g,q,xs,xh,train,future_gradient,.13*normalized(directions["recursive"]),
                        generation["recursive"]["gain"][-1]))
        feedback={}; editing={}
        if len(pending)>2:
            old_target,old_g,old_q,old_x,old_xh,ready,guard_draw,edit,return_value=pending.popleft()
            _,label=outer(old_target,ready,ledger)
            feedback=observe(track,old_target,old_g,old_q,old_x,old_xh,label,guard_draw,edit,return_value,ledger)
            editing=adapt_editors(track,ready,task(ticket,dom,47,witness),anchor,ledger,reference)
        history.append({"generation":gen+1,"arms":generation,"field_accepted":feedback,"editor_updates":editing})
    return {"ages":checkpoints,"generations":history,"transfer":assess(generation_limit,"transfer"),
            "adamw_calibration":{"radius":adam_radius,"grid":adam_grid}},snapshots


def coordinator(seed,s9,s10,fit,output,smoke,cpu):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start,wall=process_time(),perf_counter()
    ledger=Counter()
    witness=GroundedWitness(load_supplied()[0])
    original=torch.load(s9/f"seed{seed}_optimizers.pt",weights_only=True,map_location="cpu")
    prior=torch.load(s10/f"seed{seed}_checkpoints.pt",weights_only=True,map_location="cpu")
    archive=np.load(s10/f"seed{seed}_gradients.npz")
    banks=np.load(fit/f"seed{seed}_fit.npz")
    results={}; checkpoints={}
    for dom in DOMAINS:
        audit=archive_audit(seed,dom,witness,archive,banks,ledger,smoke)
        lanes={}
        for name in MODES:
            lanes[name],checkpoints[f"{dom}_{name}"]=loop(seed,dom,name,original,witness,ledger,smoke,start+cpu)
            print(seed,dom,name,"completed",flush=True)
        results[dom]={"audit":audit,"conditions":lanes,
                      "s10_reference_delta":float((prior[f"{dom}_50"]["full"]["editor"]-
                                                  original[dom][0]["F_full"]).norm())}
        dump(output/f"seed{seed}_progress.json",{"families":list(results),"cpu":process_time()-start})
    governance=instruction_audit(seed,witness,original,checkpoints,ledger,3 if smoke else 50)
    torch.save(checkpoints,output/f"seed{seed}_checkpoints.pt")
    dump(output/f"seed{seed}.json",{"seed":seed,"smoke":smoke,"families":results,"governance":governance,
        "cpu_seconds":process_time()-start,"wall_seconds":perf_counter()-wall,"work":dict(ledger),"confirmation_accessed":False})


def instruction_audit(seed,witness,original,checkpoints,ledger,changes):
    from s11_instruction import run
    return run(seed,witness,checkpoints,ledger,changes)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    for name in ("s9","s10","fit","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--cpu-seconds",type=int,default=1670)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/f"seed{a.seed}.json").is_file():
        raise SystemExit("Completed seed exists")
    coordinator(a.seed,a.s9,a.s10,a.fit,a.output,a.smoke,a.cpu_seconds)
