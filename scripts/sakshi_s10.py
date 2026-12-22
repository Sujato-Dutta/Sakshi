"""S10 per-seed predictive self-improvement, diagnostics, and sealed-free evaluation."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from s5_evidence import GroundedWitness
from sakshi_s5 import load_supplied
from sakshi_s9 import AGES as S9_AGES, SEEDS, dump
from s8_worlds import Environment
from s9_optimizer import History, SIZES, adam_step, neural_step
from s9_worlds import Task, instruction_panel
from s10_core import (Ensemble, Example, Guard, actual, basis, context, feasible, input_row,
                     normalized, outer, proposal, radius_bound, support, teaching)
from s10_worlds import DOMAINS, Structured, task


AGES = (0, 10, 30, 50)
ARMS = ("adamw", "learned_adamw", "self_referential", "fixed_predictor", "evolving_predictor",
        "full", "shuffled_feedback", "privileged")
PREDICTIVE = ARMS[3:7]


def stream(seed,domain,gen,key,witness):
    return task(seed,domain,max(1,gen),key,witness)


def learn_target(seed, domain, witness, ledger, offset):
    from s9_optimizer import init_editor
    targets = []
    for level in range(3):
        bank = init_editor(seed*53+offset+11*DOMAINS.index(domain)+level)
        for k in range(level):
            q,g = outer(bank,stream(seed,domain,k+2,offset+level,witness),ledger)
            bank = (bank+.04*normalized(g)).detach()
        targets.append(bank)
    return targets


def adam_edit(w,g,q,state=None):
    return adam_step(w,-g,History.reset(w) if state is None else state,-q,lr=.015)


def comparison_row(candidate, unmodified, observation, future, unseen, ledger, guard=None):
    raw = radius_bound(candidate)
    delta, audit = guard.apply(raw,ledger) if guard is not None else (
        raw, {"factor":1., "verified":None, "residual":0., "linear_activity":False})
    before, recipient = unmodified
    end,_ = actual(recipient+delta,unseen,ledger)
    return {"first_order":float(future@delta),"available":float(future.norm())*.13,
            "gradient_alignment":float(normalized(future)@normalized(delta)),
            "observed_alignment":float(normalized(observation)@normalized(delta)),
            "edit_norm":float(delta.norm()),"nonlinear":(end-before).tolist(),"guard":audit}


def diagnostics(seed, domain, witness, ledger, original, targets, smoke):
    entries, pairs = [], []
    for age in ((0,) if smoke else AGES):
        frozen, evolved = original[0]["F_full"], original[age]["F_full"]
        for index,target in enumerate(targets[:1] if smoke else targets):
            # All target, pilot-gradient, future-gradient, and final recipient streams are independent.
            q,g = outer(target,stream(seed,domain,age+1,130+index,witness),ledger)
            _,a = outer(target,stream(seed,domain,age+1,140+index,witness),ledger)
            _,b = outer(target,stream(seed,domain,age+1,150+index,witness),ledger)
            guard = Guard(target,stream(seed,domain,age+1,160+index,witness),ledger)
            unseen = stream(seed,domain,age+1,170+index,witness)
            before,_ = actual(target,unseen,ledger)
            candidates = {
                "frozen": (proposal(frozen,target,g,q,ledger),None),
                "evolved": (proposal(evolved,target,g,q,ledger),None),
                "adamw": (adam_edit(target,g,q)[0],None),
                "privileged": (normalized(a)*.13,None),
                "privileged_witness": (support(a,guard.normal,a.new_tensor(.025)),guard),
            }
            outcomes = {k:comparison_row(d,(before,target),g,b,unseen,ledger,check) for k,(d,check) in candidates.items()}
            x = torch.stack((g, g.sign()*g.square().mean().sqrt(), target,
                             proposal(evolved,target,g,q,ledger),guard.normal,
                             torch.full_like(g,float(q))),dim=-1)
            pairs.append((x.numpy(),a.numpy(),b.numpy(),guard.normal.numpy()))
            entries.append({"generation":age,"target":index,"future_draw_cosine":float(normalized(a)@normalized(b)),
                            "oracle_ball":.13*float(b.norm()),
                            "oracle_linear_witness":float(b@support(b,guard.normal,b.new_tensor(.025))),"edits":outcomes})
    return entries,pairs


@dataclass
class Track:
    weights: torch.Tensor
    reference: torch.Tensor
    history: History
    predictor: Ensemble | None = None
    previous: float = 0.


def tracks(initial, seed):
    return {arm:Track(initial.clone(),initial.clone(),History.reset(initial),
                      Ensemble(seed) if arm in PREDICTIVE else None) for arm in ARMS}


def training_panel(target, q, g, g_history, guard, editor, history, ledger):
    learned_residual = proposal(editor,target,g,q,ledger)-adam_edit(target,g,q)[0]
    b,rank = basis(g,g_history,learned_residual,guard.normal)
    z = context(target,g,g_history,guard.normal,q,b,history)
    return b,z,rank


def counterfactuals(target,b,z,guard,recipient,baseline,gen,ledger):
    # Deterministic, rotating signed directions, with the same draws for each treatment.
    eye = torch.eye(b.shape[1])
    out=[]
    for i in range(4):
        coeff=eye[(gen+i//2)%len(eye)]*((-1.)**i)*.13
        delta=feasible(b@coeff,guard.normal)
        future,_=actual(target+delta,recipient,ledger)
        out.append(Example(input_row(z,b.T@delta),future-baseline))
        ledger["counterfactuals"]+=1
    return out


def example_log(examples):
    return [{"encoding":e.x.tolist(),"gain":e.y.tolist()} for e in examples]


def model_edit(state, arm, target, q, g, future_g, b, z, guard, ledger):
    prediction = spread = None
    if arm in PREDICTIVE:
        delta,prediction,spread=state.predictor.choose(z,b,guard.normal,ledger)
    elif arm=="privileged":
        delta=support(future_g,guard.normal,g.new_tensor(.025))
    elif arm=="adamw":
        delta=adam_edit(target,g,q)[0]
    else:
        delta=proposal(state.weights,target,g,q,ledger)
    return radius_bound(delta),prediction,spread


def evolve_state(state,arm,domain,train,promotion,fixed,witness,ledger,gen):
    if arm in ("adamw","privileged","fixed_predictor","evolving_predictor"):
        return None
    p=state.weights
    q,g=outer(p,train,ledger)
    if arm in PREDICTIVE:
        check=Guard(p,fixed,ledger)
        b,z,_=training_panel(p,q,g,-state.history.m,check,p,(state.previous,0.,0.,gen/50),ledger)
        proposed,_,_=state.predictor.choose(z,b,check.normal,ledger)
        _,history=neural_step(p,p,-g,state.history,-q,p.new_zeros(()),SIZES)
    elif arm=="learned_adamw":
        proposed,history=adam_edit(p,g,q,state.history)
    else:
        proposed,history=neural_step(p,p,-g,state.history,-q,p.new_zeros(()),SIZES)
    delta=radius_bound(proposed)
    # The fixed protected reference checks the same acquired panel in every generation.
    original,_=actual(state.reference,fixed,ledger,5)
    protected,_=actual(p+delta,fixed,ledger,5)
    old,_=actual(p,promotion,ledger,5)
    new,_=actual(p+delta,promotion,ledger,5)
    accepted=float(protected[-1])>=float(original[-1])-.025 and float(new[-1])>=float(old[-1])-1e-7
    if accepted:
        state.weights=(p+delta).detach()
        history.update=delta.detach()
        state.history=history.detach()
    state.previous=float(new[-1] if accepted else old[-1])
    return {"accepted":accepted,"improvement":float(new[-1]-old[-1]),"protected_change":float(protected[-1]-original[-1]),
            "norm":float(delta.norm())}


def generation(seed,domain,gen,arms,target,gradient_history,witness,ledger):
    panels={name:stream(seed,domain,gen+1,key,witness) for name,key in
            (("observed",201),("train",205),("promotion",209),("audit",213),("protected",217),("oracle",231),
             ("editor_train",221),("editor_promotion",225))}
    q,g=outer(target,panels["observed"],ledger)
    _,priv=outer(target,panels["oracle"],ledger)
    _,future=outer(target,panels["audit"],ledger)
    guard=Guard(target,panels["protected"],ledger)
    b,z,rank=training_panel(target,q,g,gradient_history[0],guard,arms["self_referential"].weights,
                            gradient_history[1],ledger)
    before_train,_=actual(target,panels["train"],ledger)
    before_promotion,_=actual(target,panels["promotion"],ledger)
    before_audit,_=actual(target,panels["audit"],ledger)
    bank=counterfactuals(target,b,z,guard,panels["train"],before_train,gen,ledger)
    promotion=counterfactuals(target,b,z,guard,panels["promotion"],before_promotion,gen+1,ledger)

    def model_gate(predictor):
        d,_,_=predictor.choose(z,b,guard.normal,ledger)
        d,_=guard.apply(d,ledger)
        result,_=actual(target+d,panels["promotion"],ledger,5)
        return float(result[1])

    rows={}
    fixed=stream(seed,domain,2,229,witness)
    for arm,st in arms.items():
        begin=process_time()
        work=ledger.copy()
        promoted=None
        if arm in PREDICTIVE and (arm!="fixed_predictor" or gen<5):
            recursive=arm in ("full","shuffled_feedback")
            promoted=st.predictor.train(bank,promotion,st.weights,ledger,recursive,arm=="shuffled_feedback",
                                        model_gate if recursive else None)
        updated=evolve_state(st,arm,domain,panels["editor_train"],panels["editor_promotion"],fixed,witness,ledger,gen)
        d,predicted,spread=model_edit(st,arm,target,q,g,priv,b,z,guard,ledger)
        row=comparison_row(d,(before_audit,target),g,future,panels["audit"],ledger,guard)
        row.update(predicted=predicted,uncertainty=spread,predictor_promoted=promoted,editor=updated,
                   cpu_seconds=process_time()-begin,work=dict(ledger-work))
        rows[arm]=row
    trajectory=tuple(rows["full"]["nonlinear"])+(float(q),)
    return rows,(.75*gradient_history[0]+.25*g,trajectory),bank,promotion,rank


def assessment(seed,domain,age,arms,targets,witness,ledger):
    rows=[]
    for i,target in enumerate(targets):
        # Held-out recipients use a separate namespace, fixed across generations.
        observed=stream(seed,domain,5,310+i,witness)
        candidate=stream(seed,domain,5,320+i,witness)
        audit=stream(seed,domain,5,330+i,witness)
        protected=stream(seed,domain,5,340+i,witness)
        q,g=outer(target,observed,ledger)
        _,oracle=outer(target,candidate,ledger)
        _,future=outer(target,audit,ledger)
        guard=Guard(target,protected,ledger)
        b,z,rank=training_panel(target,q,g,g,guard,arms["self_referential"].weights,[0.]*4,ledger)
        original,_=actual(target,audit,ledger)
        comparisons={}
        for arm,st in arms.items():
            before_eval=process_time()
            d,predicted,spread=model_edit(st,arm,target,q,g,oracle,b,z,guard,ledger)
            row=comparison_row(d,(original,target),g,future,audit,ledger,guard)
            q_eval,w=actual(st.weights,audit,ledger,10,conventional=arm=="adamw")
            row.update(predicted=predicted,uncertainty=spread,learning=q_eval.tolist(),seconds=process_time()-before_eval)
            if domain=="instructions":
                row["instruction"]=audit.metrics(w,audit.audit)
            comparisons[arm]=row
        rows.append({"target":i,"basis_rank":rank,"arms":comparisons})
    return rows


def qualify_algorithm(seed,witness,ledger):
    t=stream(seed,"algorithms",1,810,witness)
    baseline=t.acquire(919,ledger)
    initial=float(-t.objective(baseline,t.audit).detach())
    _,end=teaching(torch.zeros(sum(SIZES)),t,ledger,steps=10,conventional=True)
    final=float(-t.objective(end,t.audit).detach())
    return {"initial":initial,"final":final,"gain":final-initial}


def instruction_governance(seed,witness,phi,diagnostic,ledger,changes):
    env=Environment("instructions",seed*700+287,changes,witness,challenge=True,novel=True)
    rows=[]
    structured_state = neural_state = None
    structured_history = neural_history = None
    protected = anchor_panel = anchor_loss = None
    from s9_optimizer import Constraint, constrained, blocks
    for stage in range(1,changes+1):
        first, second=env.rounds(stage)
        structured=Structured(env,stage,first,second)
        neural=Task("instructions",stage,instruction_panel(first.current,True),instruction_panel(second.stay,True),
                    instruction_panel(first.blind,False),instruction_panel(first.stay,True),env.seed)
        initialized=structured.initial(919)
        if structured_state is None:
            structured_state=initialized.requires_grad_()
            neural_state=neural.acquire(919,ledger)
            protected=structured
            anchor_panel=structured.anchor
            anchor_loss=float(protected.objective(structured_state,anchor_panel).detach())
            structured_history,neural_history=History.reset(structured_state),History.reset(neural_state)
        else:
            # Fresh authenticated table entries merge into persistent state. Preserve
            # the original protected reference by rejecting a harmful merge.
            facts=int(np.prod(structured.shapes[0]))
            delta=initialized-structured_state.detach()
            mask=torch.zeros_like(delta)
            for item,(revision,_) in structured.registry_facts.items():
                if revision==stage:
                    mask[7*item:7*(item+1)]=1
            for op, atoms in structured.registry_atoms.items():
                for arg in atoms:
                    idx=facts+49*op+7*arg
                    mask[idx:idx+7]=1
            c=Constraint("fixed_acquired_instruction",lambda w:protected.objective(w,anchor_panel),anchor_loss+.05)
            merged,_,_=constrained(structured_state,delta*mask,(c,),ledger)
            structured_state=(structured_state+merged).detach().requires_grad_()
        constraint=Constraint("fixed_acquired_instruction",lambda w:protected.objective(w,anchor_panel),anchor_loss+.05)
        sl=structured.objective(structured_state,structured.train)
        nl=neural.objective(neural_state,neural.train)
        sg,=torch.autograd.grad(sl,structured_state)
        ng,=torch.autograd.grad(nl,neural_state)
        ledger["learner_gradients"]+=2
        su,structured_history=neural_step(phi,structured_state,sg,structured_history,sl,sl.new_zeros(()),blocks(structured.shapes))
        nu,neural_history=neural_step(diagnostic,neural_state,ng,neural_history,nl,nl.new_zeros(()),blocks(neural.shapes))
        update,correction,check=constrained(structured_state,su,(constraint,),ledger)
        structured_history.update,structured_history.correction=update,correction
        structured_state=(structured_state+update).detach().requires_grad_()
        neural_state=(neural_state+nu).detach().requires_grad_()
        structured_history,neural_history=structured_history.detach(),neural_history.detach()
        rows.append({"stage":stage,"structured":structured.metrics(structured_state,structured.audit),
                     "s9_diagnostic":neural.metrics(neural_state,neural.audit),"protection":check,
                     "loss_increase":float(protected.objective(structured_state,anchor_panel).detach())-anchor_loss})
    return rows


def execute(seed,root,infile,smoke,cpu_limit):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started,wall=process_time(),perf_counter()
    ledger=Counter()
    witness=GroundedWitness(load_supplied()[0])
    original=torch.load(infile,map_location="cpu",weights_only=True)
    if set(AGES)-set(S9_AGES):
        raise RuntimeError("Requested checkpoints absent from S9 protocol")
    maxgen=1 if smoke else 50
    evalages=(0,1) if smoke else AGES
    calibration=qualify_algorithm(seed,witness,ledger)
    if calibration["gain"]<=0:
        raise RuntimeError(f"Recurrent algorithm learner failed held-out qualification: {calibration}")
    all_diag,all_raw,arrays,states={}, {}, {}, {}
    all_banks={}
    for dom in DOMAINS:
        train_targets=learn_target(seed,dom,witness,ledger,45)
        test_targets=learn_target(seed,dom,witness,ledger,47)
        all_diag[dom],records=diagnostics(seed,dom,witness,ledger,original[dom],test_targets,smoke)
        arrays[dom]=np.array([x[0] for x in records],dtype=np.float32)
        for i,name in enumerate(("future_a","future_b","normal"),1):
            arrays[f"{dom}_{name}"]=np.array([x[i] for x in records],dtype=np.float32)
        arms=tracks(original[dom][0]["F_full"],seed+100*DOMAINS.index(dom))
        checkpoints={}; rounds=[]; feature_ranks=[]; banks=[]
        hist=(torch.zeros_like(arms["self_referential"].weights),(0.,)*4)
        for g in range(maxgen+1):
            if process_time()-started>cpu_limit:
                raise TimeoutError("Per-seed CPU budget exceeded")
            if g in evalages:
                checkpoints[str(g)]=assessment(seed+5,dom,g,arms,test_targets[:1] if smoke else test_targets,witness,ledger)
                states[f"{dom}_{g}"]={name:{"editor":st.weights,"predictors":st.predictor.state() if st.predictor else None}
                                     for name,st in arms.items()}
            if g==maxgen:
                break
            row,hist,bank,prom,rank=generation(seed,dom,g,arms,train_targets[g%3],hist,witness,ledger)
            rounds.append(row); feature_ranks.append(rank); banks.append((bank,prom,arms["full"].weights))
        all_banks[dom]=banks
        all_raw[dom]={"checks":checkpoints,"rounds":rounds,"ranks":feature_ranks,
                      "counterfactuals":[{"training":example_log(bank),"promotion":example_log(promotion)}
                                         for bank,promotion,_ in banks]}
        print(f"{seed} {dom} {maxgen} generations",flush=True)
        dump(root/f"seed{seed}_partial.json",{"domains":list(all_raw),"cpu":process_time()-started})
    transfer={}
    for dom in DOMAINS:
        others=[d for d in DOMAINS if d!=dom]
        pack=tracks(original[others[0]][0]["F_full"],seed+555)
        for g in range(maxgen):
            donor=others[g%len(others)]
            bank,protected,editor=all_banks[donor][g]
            for arm in PREDICTIVE:
                if arm!="fixed_predictor" or g<5:
                    pack[arm].predictor.train(bank,protected,editor,ledger,arm in ("full","shuffled_feedback"),
                                             arm=="shuffled_feedback")
                pack[arm].weights=editor
            for arm,name in (("self_referential","self_referential"),("learned_adamw","learned_adamw")):
                pack[arm].weights=states[f"{donor}_{maxgen}"][name]["editor"]
        target=learn_target(seed+8,dom,witness,ledger,55)[:1]
        transfer[dom]=assessment(seed+9,dom,maxgen,pack,target,witness,ledger)
        states[f"leaveout_{dom}"]={name:{"editor":st.weights,"predictors":st.predictor.state() if st.predictor else None}
                                   for name,st in pack.items()}
    governance=instruction_governance(seed,witness,states[f"instructions_{maxgen}"]["full"]["editor"],
                                     original["instructions"][50]["F_full"],ledger,2 if smoke else 50)
    torch.save(states,root/f"seed{seed}_checkpoints.pt")
    np.savez_compressed(root/f"seed{seed}_gradients.npz",**arrays)
    row={"seed":seed,"smoke":smoke,"generations":maxgen,"instruction_governance":governance,
         "algorithm_qualification":calibration,"diagnostics":all_diag,"domains":all_raw,"cross_domain":transfer,
         "ledger":dict(ledger),"cpu_seconds":process_time()-started,"wall_seconds":perf_counter()-wall,
         "confirmation_accessed":False}
    dump(root/f"seed{seed}.json",row)
    print(seed,row["cpu_seconds"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=SEEDS)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--s9",type=Path,required=True)
    p.add_argument("--cpu-seconds",type=int,default=2150)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/f"seed{args.seed}.json").exists():
        raise SystemExit("Completed output exists")
    execute(args.seed,args.output,args.s9/f"seed{args.seed}_optimizers.pt",args.smoke,args.cpu_seconds)
