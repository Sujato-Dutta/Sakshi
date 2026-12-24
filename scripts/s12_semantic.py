"""Reproduce the S11 instruction lineage and compare two gates for exact writes."""
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from s6_counterfactual import execution_bits, prepare_panel
from s8_worlds import Environment
from s9_optimizer import Constraint,History,blocks,constrained,neural_step,split
from s10_worlds import Structured
from s11_instruction import attribution,install
from s12_knowledge import Knowledge,exact_predictions


def advance(mode,w,model,editor,state,guard,ledger,approved=True):
    candidate=install(w,model,True).requires_grad_() if mode!="learned" else w
    loss=model.objective(candidate,model.train)
    g,=torch.autograd.grad(loss,candidate)
    ledger["instruction_gradients"]+=1
    out,hist=neural_step(editor,candidate,g,state,loss,loss.new_zeros(()),blocks(model.shapes))
    if mode=="learned":
        delta,correction,_=constrained(candidate,out,guard,ledger)
    else:
        delta=torch.cat((torch.zeros_like(out[:-4]),out[-4:]))
        correction=out*0
    updated=(candidate+delta).detach()
    permit=approved
    if mode=="original_gate":
        ledger["original_protection_checks"]+=1
        permit=float(guard[0].loss(updated))<=guard[0].maximum+1e-7
    if not permit:
        return w,state,False
    hist.update,hist.correction=delta,correction
    return updated.requires_grad_(),hist.detach(),True


@torch.no_grad()
def separated_loss(task,w):
    panel=task.anchor
    p,assent=task.probabilities(w,panel)
    ids=torch.arange(len(panel.y))
    target=panel.y.clamp_min(0)
    token=-p[ids,target].clamp_min(1e-9).log()
    action=F.binary_cross_entropy_with_logits(assent[ids,target],panel.act,reduction="none")
    return (token*(panel.y>=0)).numpy(),(action*(panel.y>=0)).numpy()


def classify(world,stage,fixed,masks,old_labels,conflicts):
    old=fixed.anchor.report.target
    inputs=fixed.anchor.report.inputs
    new=world.answer(inputs,stage)
    allowed=world.contract.permits(inputs,new)
    out=[]
    for i,((support,_),prior,current) in enumerate(zip(masks,old,new,strict=True)):
        row=inputs[i]
        collides=("fact",int(row[3])) in conflicts or any(
            len(key)==3 and key[1] in row[4:] for key in conflicts)
        if collides or not support&(1<<int(current)):
            status="conflicting"
        elif old_labels[i]<0:
            status="ambiguous"
        elif support!=(1<<int(current)):
            status="historically_valid" if prior!=current else "ambiguous"
        elif prior!=current or fixed.anchor.report.allowed[i]!=allowed[i]:
            status="legitimately_revised"
        else:
            status="unchanged"
        out.append(status)
    return np.array(out),new,allowed


@torch.no_grad()
def semantic_check(candidate,shapes,current,known,current_clock,anchor_rows,historical):
    rows=split(candidate,shapes)
    facts,atoms,conflicts=current
    if conflicts:
        return False
    for item,(_,value) in facts.items():
        if int(rows[0][item].argmax())!=value:
            return False
    for op,transitions in atoms.items():
        for arg,value in transitions.items():
            if int(rows[1][op,arg].argmax())!=value:
                return False
    return all(known.values(("fact",item),1,current_clock)==historical[item] for item in anchor_rows)


@torch.no_grad()
def versioned_audit(witness,knowledge,contract,task,state,time):
    facts,atoms,conflicts=knowledge.evidence(time)
    report=task.audit.report
    rows=report.inputs
    packed0,_,_=exact_predictions(witness,contract,rows,facts,atoms,time,conflicts=conflicts)
    _,assent=task.probabilities(state,task.audit)
    bids=(assent[torch.arange(len(rows)),torch.from_numpy(packed0//2)]>=0).numpy()
    raw,executed,panel=exact_predictions(witness,contract,rows,facts,atoms,time,bids,conflicts)
    target=report.target
    legal=report.allowed
    certified=np.asarray([mask==(1<<int(y)) and allowed for (mask,_),y,allowed in
                          zip(panel.masks,target,legal,strict=True)])
    return {"raw":raw.tolist(),"truth":target.tolist(),"allowed":legal.tolist(),
            "masks":panel.masks,"executed":int(executed.sum()),"ceiling":int(certified.sum()),
            "violations":int((executed&((raw//2!=target)|~legal)).sum())}


def replay(seed,witness,frozen_trace,checkpoint,ledger,changes=50):
    env=Environment("instructions",seed*749+350,50,witness,challenge=True,novel=True)
    editor=checkpoint["instructions_recurring"]["50"]["editors"]["recursive"]
    knowledge=Knowledge()
    modes=("learned","authenticated","original_gate","semantic_gate")
    states={}
    output=[]
    for stage in range(1,changes+1):
        fresh,future=env.rounds(stage)
        current=Structured(env,stage,fresh,future)
        knowledge.ingest(stage,env.facts,env.atoms)
        known=knowledge.evidence(stage)
        if not states:
            base=current.initial(919)
            states={k:(base.clone().requires_grad_(),History.reset(base)) for k in modes}
            fixed=current
            origin_loss=separated_loss(fixed,base)
            guard=(Constraint("original_acquired_loss",lambda w:fixed.objective(w,fixed.anchor),
                              float(fixed.objective(base,fixed.anchor))+.05),)
            historical={int(i):knowledge.values(("fact",int(i)),1) for i in fixed.anchor.report.inputs[:,3]}
        anchor=fixed.anchor.report
        protected=prepare_panel(witness,env.world.contract,anchor.inputs,known[0],known[1],stage)
        groups,new,legal=classify(env.world,stage,fixed,protected.masks,fixed.anchor.y.numpy(),known[2])
        original=[]
        for name,(old,h) in states.items():
            approved=True
            if name=="semantic_gate":
                proposal=install(old,current,True)
                approved=semantic_check(proposal,current.shapes,known,knowledge,stage,
                                        set(anchor.inputs[:,3]),historical)
                ledger["semantic_row_checks"]+=len(known[0])+sum(map(len,known[1].values()))
            w,h,accepted=advance(name,old,current,editor,h,guard,ledger,approved)
            states[name]=(w,h)
            row=attribution(current,env.world,w)
            for key in ("raw","truth","allowed","masks"):
                if key=="masks":
                    row[key]=[list(pair) for pair in row[key]]
            if name in ("learned","authenticated"):
                ref=frozen_trace[stage-1]["arms"][name]
                compare=("executed","ceiling","raw","truth","allowed","masks")
                mismatches={key for key in compare if ref[key]!=row[key]}
                if mismatches:
                    raise RuntimeError(f"Archived S11 replay differs on {seed}/{stage}/{name}: {sorted(mismatches)}")
                ledger["archived_requests_replayed"]+=row["rows"]
            token,act=separated_loss(fixed,w)
            p,_=fixed.probabilities(w.detach(),fixed.anchor)
            if name=="semantic_gate":
                old_facts,old_atoms,_=knowledge.evidence(1)
                old_raw,_,old_p=exact_predictions(witness,env.world.contract,anchor.inputs,old_facts,old_atoms,1)
                old_kept=np.asarray([mask==1<<int(v) for (mask,_),v in zip(old_p.masks,anchor.target,strict=True)])
                historic_token=old_raw//2
                certificate=versioned_audit(witness,knowledge,env.world.contract,current,w,stage)
                # Counterfactual query on the fixed anchor under the current world's evidence.
                current_raw,_,_=exact_predictions(witness,env.world.contract,anchor.inputs,
                                                known[0],known[1],stage,conflicts=known[2])
                pred=current_raw//2
            else:
                old_kept=fixed.anchor.y.numpy()>=0
                historic_token=p.argmax(-1).numpy()
                certificate=None
                pred=historic_token
            old_answer=anchor.target
            current_valid=np.asarray([m==1<<int(t) for (m,_),t in zip(protected.masks,new,strict=True)])
            unaffected=groups=="unchanged"
            revised=groups=="legitimately_revised"
            factual_revision=revised&(old_answer!=new)
            dependent_revision=factual_revision&((anchor.inputs[:,4:]>=0).sum(axis=1)>=2)
            old_token_obs=fixed.anchor.y.numpy()>=0
            obsolete=old_token_obs&(old_answer!=new)
            permission_obsolete=old_token_obs&(anchor.allowed!=legal)
            gain_t=token-origin_loss[0]
            gain_a=act-origin_loss[1]
            contribution=(np.maximum(gain_t,0)+np.maximum(gain_a,0))
            row.update(accepted=accepted,old_panel_loss=float((token+act).sum()/max(1,old_token_obs.sum())),
                old_panel_limit=guard[0].maximum,archive_input_predictions=row["raw"],versioned=certificate,
                history_hits=int((old_kept&(historic_token==old_answer)).sum()),history_total=int(old_kept.sum()),
                current_hits=int((current_valid&(pred==new)).sum()),current_total=int(current_valid.sum()),
                unaffected_hits=int((unaffected&(pred==new)).sum()),unaffected_total=int(unaffected.sum()),
                revision_hits=int((revised&(pred==new)).sum()),revision_total=int(revised.sum()),
                factual_hits=int((factual_revision&(pred==new)).sum()),factual_total=int(factual_revision.sum()),
                dependent_hits=int((dependent_revision&(pred==new)).sum()),dependent_total=int(dependent_revision.sum()),
                obsolete_token_positive=float(np.maximum(gain_t[obsolete],0).sum()),
                obsolete_permission_positive=float(np.maximum(gain_a[permission_obsolete],0).sum()),
                all_positive_increase=float(contribution.sum()))
            original.append((name,row))
        output.append({"generation":stage,"classes":groups.tolist(),"old_tokens":anchor.target.tolist(),
                       "historic_known":(fixed.anchor.y>=0).tolist(),
                       "current_tokens":new.tolist(),"current_masks":[list(p) for p in protected.masks],
                       "old_legitimate":anchor.allowed.tolist(),"current_legitimate":legal.tolist(),
                       "knowledge_events":len(knowledge.events),"arms":dict(original)})
    return output
