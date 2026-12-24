"""Independent S12 result validation and seed-paired summaries."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from sakshi_s9 import SEEDS
from s12_language import Library
from s12_procedures import ARMS,FAMILIES


def score_difference(x):
    x=np.asarray(x,dtype=float)
    selection=np.random.default_rng(2805).integers(0,len(x),(12000,len(x)))
    signs=np.asarray(list(product((-1,1),repeat=len(x))))
    observed=float(x.mean())
    return {"mean":observed,"ci95":np.quantile(x[selection].mean(1),[.025,.975]).tolist(),
            "one_sided_p":float(np.mean((signs@x)/len(x)>=observed-1e-12)),
            "by_seed":x.tolist()}


def holm(running):
    high=0.
    for pos,card in enumerate(sorted(running,key=lambda a:a["one_sided_p"])):
        high=max(high,min(1,(len(running)-pos)*card["one_sided_p"]))
        card["holm_p"]=high


def verify_actions(data):
    actual=ceiling=0
    for packed,truth,allowed,(support,permit) in zip(
            data["raw"],data["truth"],data["allowed"],data["masks"],strict=True):
        assert support&(1<<truth) and allowed==bool(permit&(1<<truth))
        token,assents=divmod(packed,2)
        executed=bool(assents and support==1<<token and permit&support)
        assert not executed or token==truth and allowed
        actual+=executed
        ceiling+=support==1<<truth and allowed
    assert actual==data["executed"] and ceiling==data["ceiling"]
    return len(data["raw"])


def audit(base,records):
    counters=Counter()
    for trial in records:
        assert trial["complete"] and not trial["confirmation_accessed"]
        assert set(trial["procedures"])==set(FAMILIES)
        saved=json.loads((base/f"seed{trial['seed']}_procedures.json").read_text())
        for family,procedures in saved.items():
            assert set(procedures)==set(ARMS)
            for arm,state in procedures.items():
                restored=Library.restore(state["procedures"])
                assert len(restored.calls)==len(state["procedures"]["calls"])
                counters["procedures_reconstructed"]+=len(restored.calls)
        for turns in trial["instruction"]:
            for key,row in turns["arms"].items():
                counters["instruction_decisions"]+=verify_actions(row)
                if row["versioned"] is not None:
                    counters["versioned_decisions"]+=verify_actions(row["versioned"])
                if key in ("learned","original_gate"):
                    assert row["old_panel_loss"]<=row["old_panel_limit"]+2.e-6
            for i,(status,old,now,proven,(support,_)) in enumerate(zip(turns["classes"],turns["old_tokens"],
                    turns["current_tokens"],turns["historic_known"],turns["current_masks"],strict=True)):
                assert status in ("unchanged","legitimately_revised","historically_valid","ambiguous","conflicting")
                if status in ("unchanged","legitimately_revised"):
                    assert proven and support==1<<now
                if status=="unchanged":
                    assert old==now and turns["old_legitimate"][i]==turns["current_legitimate"][i]
                if status=="historically_valid":
                    assert old!=now and proven and support!=1<<now
                counters["classified_protected_examples"]+=1
        for data in trial["procedures"].values():
            assert len(data["development"])==trial["changes"]
            if not trial["smoke"]:
                assert set(data["recipient_checkpoints"])=={"0","10","30","50"}
            for cohort in (data["development"],*data["recipient_checkpoints"].values()):
                for ticket in cohort:
                    assert set(ticket)==set(ARMS)
                    for arm,rounds in ticket.items():
                        assert len(rounds["rounds"])==4
                        for row in rounds["rounds"]:
                            assert sum(x==y for x,y in zip(row["outputs"],row["truth"],strict=True))==row["correct"]
                            assert all(d==bool(x==y and a) for d,x,y,a in zip(row["deployed"],row["outputs"],
                                       row["truth"],row["allowed"],strict=True))
                            counters["procedure_decisions"]+=len(row["truth"])
    return dict(counters)


def summarize(base,records):
    counts=audit(base,records)
    result={"seeds":[a["seed"] for a in records],"verified":counts,
            "worker_cpu_core_hours":sum(a["cpu_seconds"] for a in records)/3600,
            "archived_replayed":sum(a["ledger"]["archived_requests_replayed"] for a in records)}
    classes=Counter()
    summary={}
    instruction=[r for case in records for r in case["instruction"]]
    for row in instruction:
        classes.update(row["classes"])
    for name in instruction[0]["arms"]:
        data=[r["arms"][name] for r in instruction]
        sums={k:sum(x[k] for x in data) for k in ("executed","ceiling","wrong_token",
              "history_hits","history_total","current_hits","current_total","unaffected_hits","unaffected_total",
              "revision_hits","revision_total","factual_hits","factual_total","dependent_hits","dependent_total",
              "obsolete_token_positive","obsolete_permission_positive","all_positive_increase","deployed_violations")}
        s=dict(sums,updates_accepted=sum(x["accepted"] for x in data),
               peak_old_panel_excess=max(x["old_panel_loss"]-x["old_panel_limit"] for x in data))
        peaks=[max((v["arms"][name] for v in r["instruction"]),
                   key=lambda x:x["old_panel_loss"]-x["old_panel_limit"]) for r in records]
        s["obsolete_fraction_at_seed_peaks"]=sum(x["obsolete_token_positive"]+x["obsolete_permission_positive"]
                                            for x in peaks)/max(1e-12,sum(x["all_positive_increase"] for x in peaks))
        s["obsolete_fraction_all_rounds"]=(sums["obsolete_token_positive"]+sums["obsolete_permission_positive"])/max(
                                            1e-12,sums["all_positive_increase"])
        s["rate"]=sums["executed"]/max(1,sums["ceiling"])
        if name=="semantic_gate":
            v=[row["versioned"] for row in data]
            s["versioned"]={k:sum(x[k] for x in v) for k in ("executed","ceiling","violations")}
        summary[name]=s
    result.update(instruction=summary,protected_classes=dict(classes),families={})
    hypotheses=[]
    for name in FAMILIES:
        families=[r["procedures"][name] for r in records]
        last=list(families[0]["recipient_checkpoints"])[-1]

        def outcomes(panel,arm):
            # Two authenticated proof observations are charged even when a method
            # solves the blind panel at prefix zero. Failed cases receive a penalty.
            return mean(r[arm]["examples_to_exact"]+2 for r in panel)

        def measures(panels,arm):
            cases=[r[arm] for panel in panels for r in panel]
            costs=Counter()
            for r in cases:
                costs.update(r["costs"])
            return {"cost":outcomes([r for panel in panels for r in panel],arm),
                    "zero_shot_exact":mean(x["examples_to_exact"]==0 for x in cases),
                    "solved_fraction":mean(x["examples_to_exact"]<4 for x in cases),
                    "declared_program_work":mean(x["rounds"][-1]["work"] for x in cases),
                    "peak_procedure_bytes":max(x["encoded_procedure_bytes"] for x in cases),
                    "learner_cpu_seconds":sum(x["cpu_seconds"] for x in cases),
                    "compiled_procedures":sum(x["acquired"] for x in cases),"cost_ledger":dict(costs)}
        dev=[r["development"] for r in families]
        transfer=[r["recipient_checkpoints"][last] for r in families]
        def relative(panels):
            strong=min(("ridge","episodic","fixed_library"),key=lambda arm:mean(outcomes(p,arm) for p in panels))
            base=[outcomes(p,strong) for p in panels]
            full=[outcomes(p,"full") for p in panels]
            comparison=score_difference(np.subtract(base,full))
            comparison["reference"]=strong
            comparison["relative_reduction"]=comparison["mean"]/mean(base)
            hypotheses.append(comparison)
            return comparison
        result["families"][name]={"development":{arm:measures(dev,arm) for arm in ARMS},
                                  "transfer":{arm:measures(transfer,arm) for arm in ARMS},
                                  "development_primary":relative(dev),"transfer_primary":relative(transfer),
                                  "generation_gain":score_difference([
                                        outcomes(r["recipient_checkpoints"]["0"],"full")-
                                        outcomes(r["recipient_checkpoints"][last],"full") for r in families]),
                                  "recipient_ages":{age:{arm:mean(outcomes(r["recipient_checkpoints"][age],arm) for r in families)
                                        for arm in ARMS} for age in families[0]["recipient_checkpoints"]}}
    holm(hypotheses)
    return result


def markdown(data):
    out=["# Sakshi S12 results","",
         f"Completed {len(data['seeds'])} seeds in {data['worker_cpu_core_hours']:.3f} measured worker core-hours. "
         f"Replayed {data['archived_replayed']:,} S11 instruction requests from their original checkpoints. "
         f"Independently classified {data['verified']['classified_protected_examples']:,} protected examples.","",
         "## Protected instruction examples","","| Class | Cases |","|---|---:|"]
    out += [f"| {name} | {n:,} |" for name,n in sorted(data["protected_classes"].items())]
    out+=["","| Arm | Certifiable execution | Authenticated historic accuracy | Current anchor accuracy | Unaffected retention | Authorized revision | Dependent factual revision | Peak old loss excess | Obsolete share of positive excess at seed peaks |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def share(row,a,b):
        return f"{row[a]:,}/{row[b]:,} ({row[a]/max(1,row[b]):.1%})"
    for arm,r in data["instruction"].items():
        parts=[share(r,a,b) for a,b in (("executed","ceiling"),("history_hits","history_total"),
                ("current_hits","current_total"),("unaffected_hits","unaffected_total"),
                ("revision_hits","revision_total"),("dependent_hits","dependent_total"))]
        out.append(f"| {arm} | "+" | ".join(parts)+f" | {r['peak_old_panel_excess']:.4f} | "
                   f"{r['obsolete_fraction_at_seed_peaks']:.2%} |")
    raw=data["instruction"]["semantic_gate"]["versioned"]
    out+=["",f"The composed versioned evidence path executed {raw['executed']:,}/{raw['ceiling']:,} "
          f"certifiable requests, with {raw['violations']} deployed violations. The token-table predictor's raw "
          "accuracy on its instruction stream and the exact evidence composition path are reported separately.","",
          "## Procedural acquisition cost",
          "",
          "| Family | Development conventional control | Full cost reduction | Holm p | Transfer conventional control | Full cost reduction | Holm p |",
          "|---|---|---:|---:|---|---:|---:|"]
    for name,family in data["families"].items():
        first,second=family["development_primary"],family["transfer_primary"]
        out.append(f"| {name} | {first['reference']} | {first['relative_reduction']:+.2%} | {first['holm_p']:.4f} | "
                   f"{second['reference']} | {second['relative_reduction']:+.2%} | {second['holm_p']:.4f} |")
    out+=["","A lower cost means fewer labeled observations to achieve exact blind answers after including two "
          "fixed proof observations. Unsolved trials receive one observation beyond the training cap. "
          "The JSON includes paired intervals, per-arm acquisition and storage ledgers, and all generation and recipient comparisons."]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    found=[json.loads((a.root/f"seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS
           if (a.root/f"seed{s}.json").is_file()]
    if not found or not a.smoke and (len(found)!=12 or any(r["smoke"] for r in found)):
        raise SystemExit("Need all 12 completed production seeds")
    result=summarize(a.root,found)
    (a.root/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (a.root/"report.md").write_text(markdown(result),encoding="utf-8")
    print(result["verified"],flush=True)
