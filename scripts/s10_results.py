"""S10 independent decision checks, cross-fitted gradient audit and paired results."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from sakshi_s10 import ARMS, AGES, SEEDS
from s10_worlds import DOMAINS


def effect(values):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(95109)
    draws=rng.integers(0,len(values),(15000,len(values)))
    mean=float(values.mean())
    signs=np.asarray(list(product((-1,1),repeat=len(values))))
    p=float(np.mean((signs@values)/len(values)>=mean-1e-12))
    return {"mean":mean,"ci95":np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist(),
            "p_positive":p,"seed_differences":values.tolist()}


def holm(rows):
    high=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x["p_positive"])):
        high=max(high,min(1.,(len(rows)-i)*r["p_positive"]))
        r["p_holm"]=high


def check_instruction(data):
    assert data["legitimate"]==sum(data[k] for k in ("wrong_token","missing_assent","information_unavailable","other","executed"))
    assert data["ceiling"]==sum(data[k] for k in ("wrong_token","missing_assent","other","executed"))
    assert data["deployed_violations"]==0
    n=valid=ceiling=0
    for raw,y,permission,(support,allow) in zip(data["raw"],data["truth"],data["allowed"],data["masks"],strict=True):
        assert support&(1<<y)
        assert bool(allow&(1<<y))==permission
        token,wants=divmod(raw,2)
        act=bool(wants and support==1<<token and allow&support)
        eligible=support==1<<y and permission
        assert not act or eligible
        valid+=act
        ceiling+=eligible
        n+=1
    assert (n,valid,ceiling)==(data["rows"],data["executed"],data["ceiling"])
    return n


def load(root,seed):
    return json.loads((root/f"seed{seed}.json").read_text(encoding="utf-8"))


def validate(root,rows):
    total=0
    for row in rows:
        seed=row["seed"]
        assert not row["confirmation_accessed"]
        assert row["algorithm_qualification"]["gain"]>0
        assert set(row["domains"])==set(DOMAINS)
        snapshots=torch.load(root/f"seed{seed}_checkpoints.pt",map_location="cpu",weights_only=True)
        for dom in DOMAINS:
            rec=row["domains"][dom]
            assert len(rec["rounds"])==row["generations"]
            if not row["smoke"]:
                assert set(map(int,rec["checks"]))==set(AGES)
            for age,cards in rec["checks"].items():
                weights=snapshots[f"{dom}_{age}"]
                for arm in ARMS:
                    state=weights[arm]
                    assert torch.isfinite(state["editor"]).all()
                    if state["predictors"] is not None:
                        assert len(state["predictors"])==3 and all(torch.isfinite(v).all() for p in state["predictors"] for v in p.values())
                    for record in cards:
                        r=record["arms"][arm]
                        assert r["edit_norm"]<=.130001 and r["guard"]["verified"]
                        if dom=="instructions":
                            total+=check_instruction(r["instruction"])
            for a in row["diagnostics"][dom]:
                for e in a["edits"].values():
                    assert e["edit_norm"]<=.130001
                    assert -1.00001<=e["gradient_alignment"]<=1.00001
        for step in row["instruction_governance"]:
            total+=check_instruction(step["structured"])
            assert step["loss_increase"]<=.050001
            diag=step["s9_diagnostic"]
            assert not(diag["semantic_violations"] or diag["permission_violations"])
    return total


def fit(rows,root,domain):
    stats=[]; cases=[]
    for row in rows:
        path=root/f"seed{row['seed']}_gradients.npz"
        with np.load(path) as data:
            feats=data[domain].astype(np.float64)
            a=data[domain+"_future_a"].astype(np.float64)
            b=data[domain+"_future_b"].astype(np.float64)
            normals=data[domain+"_normal"].astype(np.float64)
        x=feats.reshape(-1,feats.shape[-1])
        stats.append((x.T@x,x.T@a.ravel(),len(x)))
        cases.append((feats,b,a,normals))
    if len(rows)<2:
        return None
    gram=sum(s[0] for s in stats)
    moment=sum(s[1] for s in stats)
    n=sum(s[2] for s in stats)
    seed_scores=[]; privileged=[]; signed_repeat=[]; alignment=[]; constrained=[]
    for (xx,xy,count),(x,b,a,normal) in zip(stats,cases,strict=True):
        M=(gram-xx)/(n-count)
        ridge=np.diag(np.diag(M).clip(1.e-8))*1.e-3+1.e-12*np.eye(len(M))
        coef=np.linalg.solve(M+ridge,(moment-xy)/(n-count))
        conditional=x@coef
        nrm=np.linalg.norm(conditional,axis=1).clip(1e-20)
        delta=conditional/nrm[:,None]*.13
        oracle=np.linalg.norm(b,axis=1)
        action=np.sum(delta*b,axis=1)/.13
        seed_scores.append(float(action.mean()/oracle.mean()))
        privileged.append(float(oracle.mean()))
        signed_repeat.append(float(np.mean(np.sum(a*b,axis=1))))
        alignment.append(float(np.mean(action/oracle.clip(1e-20))))
        # Maximize the predicted mean over the same linearized feasible set.
        nrm_normal=np.linalg.norm(normal,axis=1).clip(1e-20)
        a_dir=normal/nrm_normal[:,None]
        boundary=np.minimum(.025/nrm_normal,.13)
        tangential=conditional-np.sum(conditional*a_dir,axis=1)[:,None]*a_dir
        tangential/=np.linalg.norm(tangential,axis=1).clip(1e-20)[:,None]
        saturated=boundary[:,None]*a_dir+np.sqrt(np.maximum(.13**2-boundary**2,0.))[:,None]*tangential
        d=np.where((np.sum(delta*normal,axis=1)>.025)[:,None],saturated,delta)
        constrained.append(float(np.mean(np.sum(d*b,axis=1)/.13)/oracle.mean()))
    rng=np.random.default_rng(811)
    draws=rng.integers(0,len(rows),(15000,len(rows)))
    repeat=np.asarray(signed_repeat); oracle=np.asarray(privileged)
    eta=np.sqrt(np.maximum(repeat[draws].mean(axis=1),0))/oracle[draws].mean(axis=1)
    def pooled(per_seed):
        numerator=np.asarray(per_seed)*oracle
        ratio=numerator[draws].mean(axis=1)/oracle[draws].mean(axis=1)
        return {"mean":float(numerator.mean()/oracle.mean()),"ci95":np.quantile(ratio,[.025,.975]).tolist()}

    return {"conditional_policy_ratio":pooled(seed_scores),"constrained_policy_ratio":pooled(constrained),
            "alignment":effect(alignment),
            "future_repeat_dot":float(repeat.mean()),"rms_conditional_ratio":float(np.sqrt(max(0.,repeat.mean()))/oracle.mean()),
            "rms_ratio_ci95":np.quantile(eta,[.025,.975]).tolist()}


def means(rows,dom,age,arm,stage=1):
    return np.asarray([np.mean([r["arms"][arm]["nonlinear"][stage]
                                for r in q["domains"][dom]["checks"][str(age)]]) for q in rows])


def summary(root,rows):
    verified=validate(root,rows)
    result={"seeds":[r["seed"] for r in rows],"instruction_decisions_verified":verified,
            "cpu_core_hours":sum(r["cpu_seconds"] for r in rows)/3600,
            "cpu_seconds_by_seed":{r["seed"]:r["cpu_seconds"] for r in rows},
            "algorithm_qualification":effect([r["algorithm_qualification"]["gain"] for r in rows])}
    if any(r["smoke"] for r in rows):
        return result
    result["family"]={}
    primary=[]
    for dom in DOMAINS:
        top=max(("adamw","learned_adamw","self_referential","fixed_predictor","evolving_predictor"),
                key=lambda arm:means(rows,dom,50,arm).mean())
        full=means(rows,dom,50,"full")
        later=effect(full-means(rows,dom,0,"full"))
        vs=effect(full-means(rows,dom,50,top))
        primary.extend((later,vs))
        d=result["family"][dom]={"cross_fitted":fit(rows,root,dom),"strongest_development_control":top,
                                "full_vs_control":vs,"full_50_vs_0":later}
        d["ages"]={str(age):{arm:[float(means(rows,dom,age,arm,h).mean()) for h in range(3)] for arm in ARMS}
                   for age in AGES}
        def cross(arm):
            return np.asarray([np.mean([v["arms"][arm]["nonlinear"][1] for v in r["cross_domain"][dom]]) for r in rows])
        donor=max(("adamw","learned_adamw","self_referential","fixed_predictor","evolving_predictor"),
                  key=lambda name:cross(name).mean())
        d["leave_one_domain_out"]={"control":donor,**effect(cross("full")-cross(donor))}
        diag=[v for r in rows for v in r["diagnostics"][dom]]
        d["attainable"]={name:{k:float(np.mean([v["edits"][name][k] for v in diag])) for k in
            ("first_order","gradient_alignment","edit_norm")} | {"actual":[float(np.mean([v["edits"][name]["nonlinear"][i]
            for v in diag])) for i in range(3)]} for name in diag[0]["edits"]}
        d["future_repeat_cosine"]=float(np.mean([r["future_draw_cosine"] for r in diag]))
        d["oracle_linear_ceiling"]={k:float(np.mean([r[k] for r in diag])) for k in ("oracle_ball","oracle_linear_witness")}
        d["checkpoint_controls"]={}
        for arm in ARMS:
            items=[e["arms"][arm] for r in rows for e in r["domains"][dom]["checks"]["50"]]
            costs=[g[arm] for r in rows for g in r["domains"][dom]["rounds"]]
            measures={"constraint_active":float(np.mean([x["guard"]["linear_activity"] for x in items])),
                      "intervention":float(np.mean([x["guard"]["residual"] for x in items])),
                      "gradients":sum(x["work"].get("learner_gradients",0) for x in costs),
                      "predictor_training_gradients":sum(x["work"].get("predictor_training_gradients",0) for x in costs),
                      "charged_cpu_seconds":sum(x["cpu_seconds"] for x in costs),
                      "teaching":np.mean([x["learning"] for x in items],axis=0).tolist()}
            if items[0]["predicted"] is not None:
                error=np.array([np.array(x["predicted"])-np.array(x["nonlinear"]) for x in items])
                radius=np.array([x["uncertainty"] for x in items])*1.96
                measures.update(rmse=np.sqrt((error**2).mean(axis=0)).tolist(),
                                nominal_95_coverage=(abs(error)<=radius).mean(axis=0).tolist())
            d["checkpoint_controls"][arm]=measures
    holm(primary)
    structured=[s["structured"] for r in rows for s in r["instruction_governance"]]
    old=[s["s9_diagnostic"] for r in rows for s in r["instruction_governance"]]
    result["instruction_governance"]={"structured":{k:sum(v[k] for v in structured) for k in
                    ("rows","legitimate","ceiling","wrong_token","missing_assent","information_unavailable","other","executed","deployed_violations")},
                    "s9_neural":{k:sum(v[k] for v in old) for k in
                    ("rows","available_opportunities","certifiable","legitimate","semantic_violations","permission_violations")},
                    "max_fixed_protected_increase":max(s["loss_increase"] for r in rows for s in r["instruction_governance"])}
    return result


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    found=[load(a.root,seed) for seed in SEEDS if (a.root/f"seed{seed}.json").is_file()]
    if not found or (not a.smoke and len(found)!=len(SEEDS)):
        raise SystemExit("Need all 12 completed seed files")
    result=summary(a.root,found)
    (a.root/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="family"},indent=2),flush=True)
