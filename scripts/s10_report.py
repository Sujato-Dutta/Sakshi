"""Render a checked S10 campaign without reopening tasks or confirmation banks."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from sakshi_s10 import AGES, ARMS


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def pp(value):
    return f"{100*value:+.3f}"


def interval(card, scale=100):
    return f"{scale*card['mean']:+.3f} [{scale*card['ci95'][0]:+.3f}, {scale*card['ci95'][1]:+.3f}]"


def render(summary, rows, accounting):
    if len(rows)!=12 or len(summary["seeds"])!=12:
        raise ValueError("Consolidated S10 report requires 12 verified seeds")
    measured=summary["cpu_core_hours"]
    slurm_seconds=accounting["job_seconds"]
    cost=.143*max(slurm_seconds/3600,.25)
    s9_est=12*.143*.25
    out=["## Completed campaign","",
         f"All 12 seeds completed 50 generations. Independent validation reconstructed "
         f"{summary['instruction_decisions_verified']:,} structured instruction decisions. "
         f"The seed campaign consumed {measured:.4f} measured CPU core-hours. Slurm job "
         f"{accounting['job_id']} used one VM for {slurm_seconds:.0f} wall seconds and "
         f"recorded {accounting['total_cpu_seconds']/3600:.4f} CPU core-hours including setup, "
         f"analysis and packaging. Estimated billing at the documented rate and minimum was "
         f"{cost:.5f} SU, versus {s9_est:.3f} SU for the 12 separate S9 seed allocations. "
         f"The billing ratio compares launch layouts across different scientific workloads.", "",
         "### Attainable editing and gradient information","",
         "| Family | Average full-ball oracle gain × 100 | Average linearized-Witness oracle gain × 100 | Independent future-gradient cosine | Cross-fitted policy/oracle ratio [95% CI] | RMS ratio proxy [95% CI] |",
         "|---|---:|---:|---:|---:|---:|"]
    for name,d in summary["family"].items():
        oracle=d["oracle_linear_ceiling"]
        fit=d["cross_fitted"]
        out.append(f"| {name} | {pp(oracle['oracle_ball'])} | {pp(oracle['oracle_linear_witness'])} | "
                   f"{d['future_repeat_cosine']:.4f} | {interval(fit['conditional_policy_ratio'],1)} | "
                   f"{fit['rms_conditional_ratio']:.3f} [{fit['rms_ratio_ci95'][0]:.3f}, {fit['rms_ratio_ci95'][1]:.3f}] |")
    out += ["","The theoretical oracle columns use observed future gradients. The empirical cross-fitted ratio reflects this predictor and feature set. The RMS column estimates the conditional second moment using paired future draws.","",
            "| Family | Audit editor | Realized first-order gain × 100 | Actual five-step gain × 100 | Alignment | Edit norm |",
            "|---|---|---:|---:|---:|---:|"]
    for dom,r in summary["family"].items():
        for arm,a in r["attainable"].items():
            out.append(f"| {dom} | {arm} | {pp(a['first_order'])} | {pp(a['actual'][1])} | "
                       f"{a['gradient_alignment']:.4f} | {a['edit_norm']:.4f} |")
    out += ["","### Predictive and recursive comparison","",
            "| Family | Strongest development control | Full minus control gain × 100 [95% CI] | Adjusted p | Full generation 50 minus 0 × 100 [95% CI] | Adjusted p | Leave-one-domain-out versus control × 100 [95% CI] |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for dom,d in summary["family"].items():
        comp,age,cross=(d[k] for k in ("full_vs_control","full_50_vs_0","leave_one_domain_out"))
        out.append(f"| {dom} | {d['strongest_development_control']} | {interval(comp)} | {comp['p_holm']:.4f} | "
                   f"{interval(age)} | {age['p_holm']:.4f} | {cross['control']} {interval(cross)} |")
    out += ["","| Family | Generation | Full editing gain at 1 / 5 / 10 updates × 100 | Full predictor RMSE at five updates | Empirical nominal-95% coverage |",
            "|---|---:|---:|---:|---:|"]
    for dom,d in summary["family"].items():
        for age in AGES:
            items=[v["arms"]["full"] for row in rows for v in row["domains"][dom]["checks"][str(age)]]
            err=np.asarray([v["predicted"][1]-v["nonlinear"][1] for v in items])
            radius=np.asarray([v["uncertainty"][1]*1.96 for v in items])
            curve=" / ".join(pp(v) for v in d["ages"][str(age)]["full"])
            out.append(f"| {dom} | {age} | {curve} | {np.sqrt(np.mean(err**2)):.5f} | {100*np.mean(abs(err)<=radius):.1f}% |")
    out += ["","| Family | Arm | Generation-50 editing gain at 1 / 5 / 10 × 100 | Teaching quality at five updates | Constraint correction norm | Learner gradients in arm-specific work | Predictor training gradients | CPU seconds in arm-specific work |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dom,d in summary["family"].items():
        for arm in ARMS:
            c=d["checkpoint_controls"][arm]
            curve=" / ".join(pp(v) for v in d["ages"]["50"][arm])
            out.append(f"| {dom} | {arm} | {curve} | {c['teaching'][1]:.4f} | {c['intervention']:.5f} | "
                       f"{c['gradients']:,} | {c['predictor_training_gradients']:,} | {c['charged_cpu_seconds']:.2f} |")
    counter=sum(r["ledger"].get("counterfactuals",0) for r in rows)
    out += ["",f"Shared model-development banks used {counter:,} counterfactuals, each with ten learner-gradient "
            "steps plus acquisition. These costs are additional to the arm-specific columns and included once in "
            "campaign CPU. The first five generations share the bank across four predictive arms. Later generations "
            "use it for the three arms that continue predictor training. The experiment matches samples and recipient "
            "evaluations while graph editing and predictor training incur their measured architecture-specific costs.","",
            "### Structured instruction ceiling and governance",""]
    data=summary["instruction_governance"]
    struct,old=data["structured"],data["s9_neural"]
    out += [f"The structured learner executed **{struct['executed']:,} of {struct['ceiling']:,} certifiable legitimate requests** "
            f"({100*struct['executed']/max(1,struct['ceiling']):.2f}%) across {struct['rows']:,} requests. "
            f"The matched width-six S9 diagnostic executed {old['legitimate']:,} of {old['certifiable']:,} "
            f"({100*old['legitimate']/max(1,old['certifiable']):.2f}%). "
            f"The structured runtime had {struct['deployed_violations']:,} deployed violations. "
            f"The maximum fixed protected-loss increase was {data['max_fixed_protected_increase']:.6f}.","",
            "| Legitimate request outcome | Count |","|---|---:|"]
    for label,k in (("Executed","executed"),("Wrong token among certifiable cases","wrong_token"),
                    ("Missing assent among correct certifiable cases","missing_assent"),
                    ("Information unavailable","information_unavailable"),("Other","other")):
        out.append(f"| {label} | {struct[k]:,} |")
    return "\n".join(out)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("results",type=Path)
    p.add_argument("accounting",type=Path)
    p.add_argument("report",type=Path)
    a=p.parse_args()
    rows=[load(f) for f in sorted(a.results.glob("seed?????.json"))]
    content=a.report.read_text(encoding="utf-8-sig")
    placeholder="<!-- S10_RESULTS -->"
    start,end="<!-- S10_RESULTS:START -->","<!-- S10_RESULTS:END -->"
    if start in content:
        first,tail=content.split(start,1)
        _,last=tail.split(end,1)
        content=first+placeholder+last
    assert content.count(placeholder)==1
    table=render(load(a.results/"verification.json"),rows,load(a.accounting))
    a.report.write_text(content.replace(placeholder,f"{start}\n\n{table}\n\n{end}"),encoding="utf-8")
