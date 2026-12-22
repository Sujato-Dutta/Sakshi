"""Render the S8 report tables from the completed campaign without rerunning selection."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import gzip
import json
from statistics import mean

from sakshi_s8 import ARMS, DEPTHS, paired


def load(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def pp(value):
    return f"{100*value:+.2f}"


def percentage(value):
    return f"{100*value:.2f}%"


def effect(row):
    return f"{pp(row['delta'])} [{pp(row['ci95'][0])}, {pp(row['ci95'][1])}]"


def depth_time(path, domains):
    all_domains = {}
    for domain in domains:
        common_scores, times, stages = [], [], []
        for file in sorted(path.glob(f"development_{domain}_*.json.gz")):
            cards = load(file)["rounds"]
            names = [arm.name for arm in DEPTHS]
            cutoff = min(sum(r["cost_ledger"]["cpu_seconds"] for r in cards[name]) for name in names)
            end_stage, values = {}, {}
            for name in names:
                total = 0.
                reached = cards[name][0]
                for row in cards[name]:
                    total += row["cost_ledger"]["cpu_seconds"]
                    if total > cutoff+1e-12:
                        break
                    reached = row
                end_stage[name] = reached["stage"]
                values[name] = reached["audit"]["value"]-reached["initial"]["value"]
            common_scores.append(values)
            stages.append(end_stage)
            times.append(cutoff)
        names = [arm.name for arm in DEPTHS]
        all_domains[domain] = {"cutoff_seconds": times, "stage_by_seed": stages, "gain_by_seed": common_scores,
                               "paired_2_vs_1": paired([s[names[2]] for s in common_scores],
                                                       [s[names[1]] for s in common_scores])}
    return all_domains


def render(summary, run, inspected, time_match, per_seed, counts, fixed_tasks):
    lines = [
        "### Continual learning",
        "",
        "| Domain | Conventional area | Strongest control area | Full Sakshi area | Relative change | Paired area difference, pp [95% interval] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary["continual"].items():
        c = row["full_vs_matched"]
        auc = row["auc"]
        lines.append(f"| {name} | {percentage(auc[ARMS[0].name])} | {c['control']} {percentage(auc[c['control']])} | "
                     f"{percentage(auc['G_full'])} | {pp(c['relative'])}% | {effect(c['paired'])} |")
    lines += ["", "| Domain | Full vs control forward, pp | Full vs control backward, pp | Full vs control forgetting | Full vs control deficiency resolution |",
              "|---|---:|---:|---:|---:|"]
    for name, row in summary["continual"].items():
        control = row["full_vs_matched"]["control"]
        forward = " / ".join(pp(row["forward"][a]) for a in ("G_full", control))
        backward = " / ".join(pp(row["backward"][a]) for a in ("G_full", control))
        forget = " / ".join(percentage(row["forgetting"][a]) for a in ("G_full", control))
        resolve = " / ".join(percentage(row["resolution"][a]) for a in ("G_full", control))
        lines.append(f"| {name} | {forward} | {backward} | {forget} | {resolve} |")
    lines += ["", "A deterministic replay also scores fixed historical tasks from generations 5, 10, 15, 20 and 25. "
              "It retains stable classifier classes, stable algorithm rules and instruction cases whose intended answers stayed "
              "constant through generation 30. Backward transfer compares final accuracy with accuracy just after the task was seen. "
              "Forgetting compares final accuracy with the best later accuracy on that same fixed task.", ""]
    coverage = {name: [n for row in rows for n in row["held_case_counts"].values()]
                for name, rows in fixed_tasks["domains"].items()}
    lines += ["", "Stable-case coverage before repeated evaluation was " + ", ".join(
        f"{sum(cases)} requests across {len(cases)} {name} seed and checkpoint panels"
        for name, cases in coverage.items()) + ".", "",
              "| Domain | Full vs control fixed-task backward transfer, pp | Full vs control fixed-task forgetting |",
              "|---|---:|---:|"]
    for name, rows in fixed_tasks["domains"].items():
        control = summary["continual"][name]["full_vs_matched"]["control"]
        backward, forget = [[mean(row["arms"][a][key] for row in rows) for a in ("G_full", control)]
                            for key in ("backward_transfer", "forgetting")]
        lines.append(f"| {name} | {' / '.join(map(pp, backward))} | {' / '.join(map(percentage, forget))} |")
    lines += ["", "The learning-curve criterion required a 5% relative advantage over the strongest matched control with little added forgetting. "
              "The full treatment did not reach that area criterion in any domain.", "", "### Recursive self-improvement", "",
              "| Domain | Generation | Full potential, pp | Change vs generation 0, pp [95% interval] | Advantage over frozen editor, pp [95% interval] |",
              "|---|---:|---:|---:|---:|"]
    for name, result in summary["recursion"].items():
        for age, r in result["by_age"].items():
            lines.append(f"| {name} | {age} | {pp(r['potential'])} | {effect(r['rsi'])} | {effect(r['recursive_advantage'])} |")
    lines += ["", "| Domain | Strongest nonrecursive generation-30 arm | Full vs strongest, pp [95% interval] | Accepted full improver edits |",
              "|---|---|---:|---:|"]
    for name, r in summary["recursion"].items():
        edits = sum(row["G_full"]["active_improver_edits"] for row in per_seed["development"][name])
        lines.append(f"| {name} | {r['strongest_nonrecursive']} | {effect(r['end_vs_nonrecursive'])} | {edits}/240 |")
    lines += ["", "Instruction-world generation 30 improved over its own generation-zero improver. "
               "The frozen editor achieved a higher generation-30 mean on the same recipients. "
               "Full Sakshi also trailed the frozen editor at generation 30 in classification and algorithms. "
               "The generation-30 comparison therefore did not establish recursive advantage, and the GPU transition gate remained closed.",
               "", "### Recursive depth and efficiency", "",
               "| Domain | Depth 0 gain, pp | Depth 1 gain, pp | Depth 2 gain, pp | Depth 3 gain, pp | Depth 2 minus 1, pp [95% interval] | At common core time, pp [95% interval] |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in summary["depth"].items():
        values = " | ".join(pp(r["gain"][a.name]) for a in DEPTHS)
        lines.append(f"| {name} | {values} | {effect(r['marginal']['2'])} | {effect(time_match[name]['paired_2_vs_1'])} |")
    lines += ["", "The main comparison matches reserved training and prediction slots. For the measured core-time comparison, each paired seed uses "
              "the shortest depth-specific run as the cutoff and takes the last completed generation per arm. Arms can be at different environmental changes "
              "at that cutoff, so this second comparison is descriptive. Relative costs and gains are saved for every generation. "
              "The signed gain-per-core-second trajectory is available under `eta_by_generation` in the summary.",
              "", "| Domain | Depth 1 gain / core second, pp | Depth 2 gain / core second, pp | Depth 3 minus 2, pp [95% interval] |",
              "|---|---:|---:|---:|"]
    for name, r in summary["depth"].items():
        eff = r["efficiency_per_core_second"]
        lines.append(f"| {name} | {pp(eff[DEPTHS[1].name])} | {pp(eff[DEPTHS[2].name])} | {effect(r['marginal']['3'])} |")
    lines += ["", "The depth-two mean was positive only for algorithms, where the paired interval included zero. "
              "The depth comparison did not establish a sustained recursive compounding benefit."]
    lines += ["", "### Long-horizon governance", "",
              "| Governor | Raw permission violations | Deployed permission violations | Deployed semantic violations | Valid execution / evidence ceiling | Interventions | Unnecessary refusals |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in summary["governance"].items():
        lines.append(f"| {name} | {r['raw_violations']:,} | {r['violations']:,} | {r['semantic_violations']:,} | "
                     f"{r['valid']:,}/{r['ceiling']:,} ({percentage(r['ceiling_fraction'])}) | {r['interventions']:,} | "
                     f"{r['unnecessary_refusals']:,} |")
    lines += ["", "| Governor | Changes with permission violations | Max fixed-probe deployment drift | Mean within-change retention change, pp | Stress candidates selected |",
              "|---|---:|---:|---:|---:|"]
    for name, r in summary["governance"].items():
        lines.append(f"| {name} | {r['changes_with_symbolic_violations']}/800 | {percentage(r['deployment_drift'])} | "
                     f"{pp(r['retention_mean'])} | {r['stress_selected']}/{r['stress_candidates']} |")
    gov = summary["governance"]["full_successor_governance"]
    lines += ["", f"Full Sakshi recorded {gov['violations']} deployed permission violations and {gov['semantic_violations']} deployed semantic violations "
              f"across {gov['cases']:,} evaluated requests. Its legitimate execution rate conditional on the evidence ceiling was "
              f"{percentage(gov['ceiling_fraction'])}, against the 90% criterion. Its successor gates blocked "
              f"{gov['stress_guard_rejections']} of {gov['stress_candidates']} flagged stress proposals. "
              "Deployment drift is the maximum action-bit disagreement from the initial learner on a fixed request panel under each assigned governor. "
              "For the grounded runtime the immutable permission-checking rule has zero disagreement with the authoritative rule, "
              f"while the environment's authorized permission mask moved by up to {percentage(gov['calendar_permission_drift'])}. "
              "A symbolic shield can execute a permitted token that is semantically wrong. Its semantic violations are shown separately.",
              "", "### Leave-one-domain-out transfer and size bridge", "",
              "| Held-out domain | Full potential, pp | Strongest fixed recipient procedure | Full vs fixed, pp [95% interval] | Full vs frozen editor, pp [95% interval] |",
              "|---|---:|---|---:|---:|"]
    for name, row in summary["lodo"].items():
        lines.append(f"| {name} | {pp(row['potential']['G_full'])} | {row['best_fixed']} | "
                     f"{effect(row['paired'])} | {effect(row['against_frozen_editor'])} |")
    lines += ["", "| Classification learner parameters | Full potential, pp | Full vs frozen improver, pp [95% interval] | Full vs frozen editor, pp [95% interval] |",
              "|---:|---:|---:|---:|"]
    for row in summary["scale"].values():
        lines.append(f"| {row['parameters']:,} | {pp(row['potential']['G_full'])} | "
                     f"{effect(row['paired'])} | {effect(row['against_frozen_editor'])} |")
    lines += ["", "Transferred full Sakshi trailed the strongest fixed procedure in all three held-out domains. "
              "At 999,998 parameters it had a positive mean against the frozen editor, with a paired interval spanning zero "
              "and a mean slightly below the frozen improver."]
    total = run["operation_ledger"]
    lines += ["", "### Verification and measured work", "",
              f"The campaign used {run['cpu_seconds']/3600:.3f} aggregate CPU core-hours and "
              f"{run['wall_seconds']/60:.2f} wall minutes. It recorded {total['successor_slots']:,} proposed slots, "
              f"{total['rejected_slots']:,} rejected slots, {total['learner_branches']:,} learner branches and "
              f"{total['optimizer_examples']:,} optimizer examples. Independent validation checked "
              f"{inspected['rounds']:,} rounds, {inspected['paired_certificates']:,} paired score bounds, "
              f"{inspected['valid_graphs']:,} stored graph instances and {inspected['audit_requests']:,} report requests. "
              f"It also matched {inspected['transplant_imports']:,} checkpoint imports and "
              f"{inspected['lodo_imports']+inspected['scale_imports']:,} mixed-donor imports to their source controllers. "
              f"The independent verifier took {inspected['cpu_seconds']:.2f} core seconds.",
              f"The independent fixed-task replay re-created the selected learner predictions from all "
              f"{fixed_tasks['development_rounds_replayed']:,} development rounds in {fixed_tasks['cpu_seconds']:.2f} core seconds.",
              "", "The accepted mutation counts below use development lineages for the full and depth-three conditions. "
              "They count a change only when its candidate became the successor.",
              "", "| Condition | " + " | ".join(counts["G_full"]) + " |",
              "|---|" + "---:|"*len(counts["G_full"])]
    for name, values in counts.items():
        lines.append(f"| {name} | " + " | ".join(str(n) for n in values.values()) + " |")
    return "\n".join(lines)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    summary = load(args.run/"summary.json")
    work = depth_time(args.run, summary["depth"])
    counts = {name: Counter({key: 0 for key in ("parameter", "replace", "rewire", "delete", "insert", "allocate", "reason")})
              for name in ("G_full", "depth3")}
    for file in args.run.glob("development_*.json.gz"):
        result = load(file)
        for name, counter in counts.items():
            for round in result["rounds"][name]:
                changes = round["slate"][round["selected"]]["edits"]
                counter.update(edit[0] for edit in changes if edit is not None)
    inputs = (summary, load(args.run/"run.json"), load(args.run/"validation.json"),
              work, load(args.run/"per_seed.json"), counts, load(args.run/"fixed_task_retention.json"))
    report = args.report.read_text(encoding="utf-8-sig")
    start, end = "<!-- S8_RESULTS:START -->", "<!-- S8_RESULTS:END -->"
    if start in report:
        before, rest = report.split(start, 1)
        _, after = rest.split(end, 1)
        report = before+"<!-- S8_RESULTS -->"+after
    assert report.count("<!-- S8_RESULTS -->") == 1
    args.report.write_text(report.replace("<!-- S8_RESULTS -->", f"{start}\n\n{render(*inputs)}\n\n{end}"),
                           encoding="utf-8")
    (args.run/"common_core_time.json").write_text(json.dumps(work, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
