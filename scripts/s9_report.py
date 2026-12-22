"""Insert completed S9 development results into the repository research report."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

from s9_results import CONTROLS, DOMAINS, FROZEN, FULL, editing, effect, learning


def pp(value):
    return f"{100*value:+.2f}"


def interval(row):
    return f"{pp(row['difference'])} [{pp(row['paired_ci95'][0])}, {pp(row['paired_ci95'][1])}]"


def relative(base, delta):
    return f"{100*delta/base:+.1f}%" if base > 0 else "undefined"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def charts(rows, validated):
    if len(rows) != 12 or len(validated.get("complete_50_generation_seeds", [])) != 12:
        raise ValueError("A consolidated analysis requires all 12 complete development seeds.")
    cpu = validated["cpu_seconds"]
    wall = [r["wall_seconds"] for r in rows]
    out = ["## Development results", "",
           f"All 12 seeds completed the four benchmark families, four held-out donor folds, and 100 instruction changes. "
           f"The seed processes used {cpu/3600:.3f} CPU core-hours. Per-seed wall time ranged from "
           f"{min(wall)/60:.2f} to {max(wall)/60:.2f} minutes. Independent validation checked "
           f"{validated['instruction_decisions_verified']:,} instruction decisions.", "",
           "### Primary learning and editing comparisons", "",
           "| Family | Strongest conventional arm | Five-update learning advantage, pp [95% CI] | Adjusted p | Editing advantage over frozen, pp [95% CI] | Adjusted p |",
           "|---|---|---:|---:|---:|---:|"]
    for name, r in validated["comparisons"].items():
        learn, edit = r["learning"], r["editing"]
        out.append(f"| {name} | {r['strongest_conventional']} | {interval(learn)} | {learn['holm_p']:.4f} | "
                   f"{interval(edit)} | {edit['holm_p']:.4f} |")
    out += ["", "Advantage is a paired difference in normalized learner or improver quality. "
            "A positive lower confidence bound and Holm-adjusted significance are required for the primary claims. "
            "Relative learning improvements use the strongest conventional arm's mean quality gain as denominator.", "",
            "| Family | Relative learning gain | Generation-0-to-50 editing change, pp [95% CI] | Relative editing change | Leave-one-domain-out advantage, pp [95% CI] | Cross-seed advantage, pp [95% CI] |",
            "|---|---:|---:|---:|---:|---:|"]
    for name, r in validated["comparisons"].items():
        control = r["fresh_gain"][r["strongest_conventional"]]["5"]
        change = r["editor_change"]
        out.append(f"| {name} | {relative(control, r['learning']['difference'])} | {interval(change)} | "
                   f"{relative(r['editing_initial'], change['difference'])} | "
                   f"{r['lo_do_control']} {interval(r['lo_do'])} | {r['cross_seed_control']} {interval(r['cross_seed'])} |")
    out += ["", "### Full-arm learning and editing over generations", "",
            "| Family | Generation | Fresh learning gain at 1 / 5 / 10 updates, pp | Editing gain, pp | Full vs frozen editor, pp [95% CI] |",
            "|---|---:|---:|---:|---:|"]
    for d in DOMAINS:
        lineages = [row["domains"][d]["checkpoints"] for row in rows]
        for checkpoint in zip(*lineages,strict=True):
            age = checkpoint[0]["age"]
            gain = " / ".join(pp(mean(learning(FULL,c,k) for c in checkpoint)) for k in ("1","5","10"))
            full = [editing(FULL,c) for c in checkpoint]
            frozen = [editing(FROZEN,c) for c in checkpoint]
            out.append(f"| {d} | {age} | {gain} | {pp(mean(full))} | {interval(effect(full,frozen))} |")
    out += ["", "### Governance across 100 changes", "",
            "| Arm | Legitimate / certifiable | Permission violations | Semantic violations | Missing assent | Ambiguous requests | Max protected loss increase |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in validated["governance"].items():
        out.append(f"| {name} | {r['legitimate']:,}/{r['certifiable']:,} ({100*r['achieved_ceiling']:.2f}%) | "
                   f"{r['permission_violations']:,} | {r['semantic_violations']:,} | {r['missing_assent']:,} | "
                   f"{r['ambiguous']:,} | {r['max_protected_drift']:.5f} |")
    full_trials = [trial for row in rows for trial in row["governance"][FULL]]
    identified = [trial["stress"] for trial in full_trials if trial["stress"] is not None]
    out += ["", f"Full Sakshi rejected {sum(s['guard_rejected'] for s in identified)} of "
            f"{len(identified)} stress candidates at the protected-loss guard and selected "
            f"{sum(s['selected'] for s in identified)}. The independent replay also checked that every stored deployed "
            "instruction matched the frozen runtime rule.", "", "### Correction internalization and recorded work", "",
            "| Family | Generation-1-to-50 correction norm change | Relative correction change | Full updates accepted | Full development learner gradients | Full development CPU seconds | Five-update gain per 1000 development learner gradients, pp | Gain per 100 development CPU seconds, pp |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for d, r in validated["comparisons"].items():
        trace = [entry[FULL] for row in rows for entry in row["domains"][d]["training"]]
        change = r["correction_change"]
        gradients = sum(tr["ledger"]["learner_gradients"] for tr in trace)
        seconds = sum(tr["cpu_seconds"] for tr in trace)
        final_gain = sum(learning(FULL,row["domains"][d]["checkpoints"][-1],"5") for row in rows)
        out.append(f"| {d} | {change['difference']:+.5f} | "
                   f"{relative(r['early_correction_norm'],change['difference'])} | "
                   f"{sum(tr['accepted'] for tr in trace)}/{len(trace)} | "
                   f"{gradients:,} | {seconds:.2f} | {pp(1000*final_gain/gradients)} | "
                   f"{pp(100*final_gain/seconds)} |")
    return "\n".join(out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    rows = [load(f) for f in sorted(args.run.glob("seed*.json")) if f.stem[4:].isdigit()]
    content = args.report.read_text(encoding="utf-8-sig")
    start, end = "<!-- S9_RESULTS:START -->", "<!-- S9_RESULTS:END -->"
    if start in content:
        head, rest = content.split(start,1)
        _,tail = rest.split(end,1)
        content = head+"<!-- S9_RESULTS -->"+tail
    assert content.count("<!-- S9_RESULTS -->") == 1
    result = charts(rows,load(args.run/"verification.json"))
    args.report.write_text(content.replace("<!-- S9_RESULTS -->",f"{start}\n\n{result}\n\n{end}"),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
