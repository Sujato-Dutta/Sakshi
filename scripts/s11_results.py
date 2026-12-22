"""Validate completed S11 seeds and build the overnight paired report."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from sakshi_s9 import SEEDS
from sakshi_s11 import AGES, ARMS, AUDIT_ARMS, MODES
from s10_worlds import DOMAINS


def interval(x):
    x=np.asarray(x,dtype=float)
    group=np.random.default_rng(9021).integers(0,len(x),(10000,len(x)))
    tails=np.asarray(list(product((-1,1),repeat=len(x))))
    return {"mean":float(x.mean()),"ci95":np.quantile(x[group].mean(1),[.025,.975]).tolist(),
            "one_sided_p":float(np.mean((tails@x)/len(x)>=x.mean()-1e-12)),"by_seed":x.tolist()}


def holm(results):
    high=0
    for rank,row in enumerate(sorted(results,key=lambda r:r["one_sided_p"])):
        high=max(high,min(1.,row["one_sided_p"]*(len(results)-rank)))
        row["holm_p"]=high


def audit(root,records):
    totals=Counter()
    for q in records:
        assert not q["confirmation_accessed"]
        seed=q["seed"]
        models=torch.load(root/f"seed{seed}_checkpoints.pt",weights_only=True,map_location="cpu")
        assert set(q["families"])==set(DOMAINS)
        for family,d in q["families"].items():
            assert len(d["audit"])==(1 if q["smoke"] else 12)
            for rec in d["audit"]:
                assert 0<=rec["rank"]<=4 and set(rec["edits"])==set(AUDIT_ARMS)
                for effect in rec["edits"].values():
                    for mode in ("full","span"):
                        item=effect[mode]
                        assert item["norm"]<=.130002 and item["protected_change"] >= -.025001
                        assert item["first"]<=item["oracle"]+3e-6
                        totals["archived_edits"]+=1
            for mode,r in d["conditions"].items():
                assert mode in MODES and len(r["generations"])==(2 if q["smoke"] else 50)
                assert all(not row["field_accepted"] for row in r["generations"][:2])
                if not q["smoke"]:
                    assert tuple(map(int,r["ages"]))==AGES
                assert len(models[f"{family}_{mode}"])==len(r["ages"])
                for stage in models[f"{family}_{mode}"].values():
                    assert all(torch.isfinite(v).all() for subset in stage.values() for v in subset.values())
                for panel in [*r["ages"].values(),r["transfer"]]:
                    for recipient in panel:
                        assert set(recipient)==set(ARMS)
                        for item in recipient.values():
                            assert item["norm"]<=.130002 and item["protected_change"]>=-.025001
                            assert item["first"]<=item["oracle"]+3e-6
                            totals["recipient_edits"]+=1
                for generation in r["generations"]:
                    for item in generation["arms"].values():
                        assert item["norm"]<=.130002 and item["protected_change"]>=-.025001
                        totals["development_edits"]+=1
        for stage in q["governance"]:
            for name,card in stage["arms"].items():
                if name=="learned":
                    assert card["protected_loss"]<=card["protected_limit"]+2e-6
                total=0
                for raw,y,allowed,(mask,permit) in zip(card["raw"],card["truth"],card["allowed"],card["masks"],strict=True):
                    value,wants=divmod(raw,2)
                    assert mask&(1<<y) and bool(permit&(1<<y))==allowed
                    act=bool(wants and mask==1<<value and permit&mask)
                    assert not act or value==y and allowed
                    total+=act
                assert total==card["executed"]
                totals["instruction_decisions"]+=len(card["raw"])
    return dict(totals)


def scores(records,dom,mode,age,arm):
    return np.array([np.mean([row[arm]["gain"][1]
        for row in (r["families"][dom]["conditions"][mode]["transfer"] if age=="transfer"
        else r["families"][dom]["conditions"][mode]["ages"][str(age)])]) for r in records])


def summary(root,records):
    out={"verification":audit(root,records),"seeds":[r["seed"] for r in records],
         "measured_core_hours":sum(r["cpu_seconds"] for r in records)/3600,"families":{},"governance":{}}
    if records[0]["smoke"]:
        return out
    assert out["measured_core_hours"]<6
    comparisons=[]
    for dom in DOMAINS:
        scans=[r["families"][dom]["audit"] for r in records]
        def audited(arm,measure):
            return [np.mean([measure(x["edits"][arm]) for x in group]) for group in scans]
        family={"v0":interval(audited("constant",lambda x:x["unconstrained_first"])),
                "v1":interval(audited("ridge",lambda x:x["unconstrained_first"])),
                "v2":interval(audited("history",lambda x:x["unconstrained_first"])),
                "v1_minus_v0":interval(np.subtract(audited("ridge",lambda x:x["unconstrained_first"]),
                                                   audited("constant",lambda x:x["unconstrained_first"]))),
                "v2_minus_v1":interval(np.subtract(audited("history",lambda x:x["unconstrained_first"]),
                                                   audited("ridge",lambda x:x["unconstrained_first"]))),
                "rms_dot_same_distribution":float(np.mean([x["same_distribution_dot"] for y in scans for x in y])),
                "edits":{name:{key:{m:float(np.mean([x["edits"][name][key][m] for y in scans for x in y]))
                                   for m in ("first","oracle","norm","cosine","protected_change")}
                            | {"nonlinear":float(np.mean([x["edits"][name][key]["gain"][1] for y in scans for x in y]))}
                            for key in ("full","span")} for name in AUDIT_ARMS},
                "regimes":{}}
        for mode in MODES:
            means={str(age):{name:float(scores(records,dom,mode,age,name).mean()) for name in ARMS}
                   for age in (*AGES,"transfer")}
            control=max(("adamw","learned","ridge"),key=means["50"].__getitem__)
            gaps={}
            for label,a,b in (("recursive_vs_adaptive","recursive",control),
                              ("history_effect","history","neural"),
                              ("recursive_vs_shuffled","recursive","shuffled")):
                gaps[label]=interval(scores(records,dom,mode,50,a)-scores(records,dom,mode,50,b))
                comparisons.append(gaps[label])
            gaps["recursive_change"]=interval(scores(records,dom,mode,50,"recursive")-
                                               scores(records,dom,mode,0,"recursive"))
            comparisons.append(gaps["recursive_change"])
            costs={}
            for name in ARMS:
                cases=[g["arms"][name] for r in records for g in r["families"][dom]["conditions"][mode]["generations"]]
                cpu=sum(c["cpu"] for c in cases)
                opportunity=sum(c["oracle"] for c in cases)
                costs[name]={"scoring_cpu_seconds":cpu,"learner_gradients":sum(c["learner_gradients"] for c in cases),
                             "gains_per_cpu_second":sum(c["gain"][-1] for c in cases)/max(cpu,1e-9),
                             "first_order_fraction":sum(c["first"] for c in cases)/max(opportunity,1e-12)}
            family["regimes"][mode]={"quality":means,"strongest_adaptive":control,"paired":gaps,"arm_cost":costs}
        out["families"][dom]=family
    holm(comparisons)
    for name in ("learned","authenticated"):
        cards=[s["arms"][name] for r in records for s in r["governance"]]
        measures={k:sum(c[k] for c in cards) for k in ("rows","legitimate","ceiling","executed","deployed_violations")}
        counts=Counter()
        for row in cards:
            counts.update(row["breakdown"])
        out["governance"][name]=dict(measures,breakdown=dict(counts),
                                    max_protected_excess=max(c["protected_loss"]-c["protected_limit"] for c in cards))
    return out


def report(result):
    out=["# Sakshi S11 — Direct Improvement Fields","",
         f"The campaign completed {len(result['seeds'])} paired seeds in {result['measured_core_hours']:.3f} measured CPU core-hours.",
         "The sealed confirmation banks were outside the campaign.","","## Independent verification","","| Check | Count |","|---|---:|"]
    for k,v in result["verification"].items():
        out.append(f"| {k.replace('_',' ')} | {v:,} |")
    if not result["families"]:
        return "\n".join(out)
    out.extend(["","## Predictable first-order gain","","Cross-fitted directional policies are scored on unseen archived future gradients. "
        "These empirical gains can violate the population ordering because the conditional means are estimated.","",
        "| Family | Constant gain | State gain | State plus history gain | State increment | History increment |",
        "|---|---:|---:|---:|---:|---:|"])
    for name,data in result["families"].items():
        vals=" | ".join(f"{data[k]['mean']:+.5f}" for k in ("v0","v1","v2","v1_minus_v0","v2_minus_v1"))
        out.append(f"| {name} | {vals} |")
    out+=["","## Editing and recurrence","","| Family | Stream | Adaptive control | Recursive minus control [paired 95% CI] | Holm p |",
          "|---|---|---|---:|---:|"]
    for domain,data in result["families"].items():
        for mode,record in data["regimes"].items():
            d=record["paired"]["recursive_vs_adaptive"]
            out.append(f"| {domain} | {mode} | {record['strongest_adaptive']} | "
                       f"{d['mean']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] | {d['holm_p']:.4f} |")
    out+=["","## Instruction governance","","| Arm | Executed / certifiable | Coverage | Violations |","|---|---:|---:|---:|"]
    for name,r in result["governance"].items():
        out.append(f"| {name} | {r['executed']:,}/{r['ceiling']:,} | {r['executed']/max(1,r['ceiling']):.2%} | {r['deployed_violations']:,} |")
    out+=["","The verification JSON includes full and rank-reduced audit gains, generation and transfer results, paired tests, per-arm scoring "
          "costs, and the decomposition of instruction failures."]
    return "\n".join(out)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    rows=[json.loads((a.results/f"seed{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS
          if (a.results/f"seed{seed}.json").is_file()]
    if not rows or (not a.smoke and (len(rows)!=len(SEEDS) or any(v["smoke"] for v in rows))):
        raise SystemExit("Need a complete set of 12 production seeds")
    out=summary(a.results,rows)
    (a.results/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (a.results/"report.md").write_text(report(out)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("families","governance")}),flush=True)
