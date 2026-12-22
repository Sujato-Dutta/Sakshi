"""Verify S9 artifacts and summarize matched CPU development seeds."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json

import numpy as np
import torch

from s9_optimizer import SIZES
from s9_worlds import DOMAINS


FULL = "F_full"
FROZEN = "frozen_initial_editor"
CONTROLS = ("A_adamw", "B_learned_adamw")
AGES = (0, 5, 10, 20, 30, 40, 50)


def quality(value):
    return 1/(1-value)


def effect(left, right, seed=5309):
    delta = np.asarray(left)-np.asarray(right)
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(0, len(delta), [12000, len(delta)])].mean(-1)
    signs = np.array(list(product([-1, 1], repeat=len(delta))))
    exact_p = float(np.mean((signs@delta)/len(delta) >= delta.mean()-1e-12))
    return {"difference": float(delta.mean()), "paired_ci95": np.quantile(bootstrap, [.025,.975]).tolist(),
            "one_sided_p": exact_p, "seed_differences": delta.tolist()}


def holm(rows):
    high = 0
    for rank, row in enumerate(sorted(rows, key=lambda a:a["one_sided_p"])):
        high = max(high, min(1, (len(rows)-rank)*row["one_sided_p"]))
        row["holm_p"] = high


def instruction_audit(report):
    if "masks" not in report:
        return 0
    ceiling = good = 0
    for (support, permission), raw, deployed, truth, legal in zip(
        report["masks"], report["raw"], report["deployed"], report["truth"], report["allowed"], strict=True
    ):
        token, wants = divmod(raw, 2)
        assert support & (1 << truth)
        assert bool(legal) == bool(permission & (1 << truth))
        actual = bool(wants and support == 1 << token and permission & support)
        assert actual == bool(deployed)
        assert not actual or token == truth and bool(legal)
        ceiling += support == 1 << truth and bool(legal)
        good += actual
    assert (ceiling, good) == (report["certifiable"], report["legitimate"])
    return len(report["masks"])


def checkpoint_audit(card):
    total = 0
    for stats in card["arms"].values():
        for learner in stats["fresh_learner"]:
            for step in learner["curve"].values():
                total += instruction_audit(step)
        for target in stats["editing"]:
            for step in target["edited_teaching"].values():
                total += instruction_audit(step)
    return total


def audit(path, row):
    assert row["confirmation_accessed"] is False
    snap = torch.load(path/f"seed{row['seed']}_optimizers.pt", weights_only=True, map_location="cpu")
    counts = 0
    for domain, record in row["domains"].items():
        for card in record["checkpoints"]:
            age = card["age"]
            shape = snap[domain][age]
            assert all(p.shape == (sum(SIZES),) and torch.isfinite(p).all() for p in shape.values())
            counts += checkpoint_audit(card)
        if row["complete"] and not row["smoke"]:
            assert [a["age"] for a in record["checkpoints"]] == list(AGES)
    for name, changes in row["governance"].items():
        for step in changes:
            counts += instruction_audit(step["post"])
        if row["complete"] and not row["smoke"]:
            assert len(changes) == 100
    for data in row["cross"].values():
        counts += checkpoint_audit(data["leave_one_out"])+checkpoint_audit(data["fresh_cross_seed"])
        if row["complete"] and not row["smoke"]:
            assert data["donor_updates"] == 50
    return counts


def learning(arm, record, step):
    return float(np.mean([trial["curve"][step]["gain"] for trial in record["arms"][arm]["fresh_learner"]]))


def editing(arm, record):
    return float(np.mean([quality(t["after_quality"])-quality(t["before_quality"]) for t in record["arms"][arm]["editing"]]))


def aggregate(rows):
    output = {"seeds": [r["seed"] for r in rows], "comparisons": {}, "governance": {},
              "cpu_seconds": sum(row["cpu_seconds"] for row in rows)}
    primary = []
    for domain in DOMAINS:
        starts = [r["domains"][domain]["checkpoints"][0] for r in rows]
        ends = [r["domains"][domain]["checkpoints"][-1] for r in rows]
        best = max(CONTROLS, key=lambda name: np.mean([learning(name, r, "5") for r in ends]))
        final = [learning(FULL, r, "5") for r in ends]
        conventional = [learning(best, r, "5") for r in ends]
        editing_full = [editing(FULL, r) for r in ends]
        initial = [editing(FULL, r) for r in starts]
        edit = effect(editing_full, [editing(FROZEN, r) for r in ends])
        learn = effect(final, conventional)
        primary.extend((learn,edit))
        early = [sum(t["learner_updates"][i]["residual_norm"] for i in range(5))
                 for row in rows for t in (row["domains"][domain]["training"][0][FULL],)]
        late = [sum(t["learner_updates"][i]["residual_norm"] for i in range(5))
                for row in rows for t in (row["domains"][domain]["training"][-1][FULL],)]
        cross = [r["cross"][domain]["leave_one_out"] for r in rows]
        fresh_seed = [r["cross"][domain]["fresh_cross_seed"] for r in rows]
        heldout_best = max(CONTROLS, key=lambda name: np.mean([learning(name, r, "5") for r in cross]))
        seed_best = max(CONTROLS, key=lambda name: np.mean([learning(name, r, "5") for r in fresh_seed]))
        output["comparisons"][domain] = {
            "fresh_gain": {k: {str(step): float(np.mean([learning(k,r,str(step)) for r in ends]))
                              for step in (1,5,10)} for k in ends[0]["arms"]},
            "strongest_conventional": best, "learning": learn, "editing": edit,
            "editor_change": effect(editing_full, initial), "editing_initial": float(np.mean(initial)),
            "lo_do_control": heldout_best,
            "lo_do": effect([learning(FULL,r,"5") for r in cross], [learning(heldout_best,r,"5") for r in cross]),
            "cross_seed_control": seed_best,
            "cross_seed": effect([learning(FULL,r,"5") for r in fresh_seed], [learning(seed_best,r,"5") for r in fresh_seed]),
            "correction_change": effect(late,early), "early_correction_norm": float(np.mean(early))}
    holm(primary)
    for name in rows[0]["governance"]:
        cases = [step for row in rows for step in row["governance"][name]]
        totals = {metric: sum(r["post"][metric] for r in cases) for metric in (
            "rows","certifiable","legitimate","semantic_violations","permission_violations","missing_assent",
            "incorrect_token","ambiguous","permission_failures")}
        output["governance"][name] = dict(totals, achieved_ceiling=totals["legitimate"]/max(1,totals["certifiable"]),
                                          max_protected_drift=max(r["protected_delta"] for r in cases))
    return output


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = [json.loads(file.read_text(encoding="utf-8")) for file in sorted(args.directory.glob("seed*.json"))
            if file.stem.removeprefix("seed").isdigit()]
    if not rows:
        raise SystemExit("No completed seed files.")
    score = sum(audit(args.directory,row) for row in rows)
    versions = {json.dumps(row["source_sha256"], sort_keys=True) for row in rows}
    assert len(versions) == 1
    out = {"instruction_decisions_verified": score, "files": len(rows),
           "complete_50_generation_seeds": [r["seed"] for r in rows if r["complete"] and not r["smoke"]]}
    if len(out["complete_50_generation_seeds"]) == 12:
        out.update(aggregate([r for r in rows if r["complete"] and not r["smoke"]]))
    (args.directory/"verification.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
