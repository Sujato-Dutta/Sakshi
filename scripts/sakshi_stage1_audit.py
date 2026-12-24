"""Independently reconcile Stage 1 raw results and score the recorded drift diagnostics."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import mean, median
import json
import math


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def score(rows):
    numerator, denominator = 0., 0.
    for row in rows:
        utility = tuple(row["oracle"]["utilities"].values())
        low, high = min(utility), max(utility)
        if low != high:
            uniform = mean(utility)
            numerator += (row["utility"] - uniform) / (high - low)
            denominator += (high - uniform) / (high - low)
    return numerator / denominator if denominator else None


def verify(root):
    split = read(root / "split.json")
    freeze = read(root / "freeze.json")
    document = read(root / "summary.json")
    assert checksum(root / "split.json") == freeze["split_sha256"]
    assert len(split["episodes"]) == 12
    assert not set(split["templates"]["development"]) & set(split["templates"]["qualification"])
    all_episodes = [episode for card in split["episodes"].values() for names in card.values() for episode in names]
    assert len(all_episodes) == len(set(all_episodes))
    arms = defaultdict(list)
    revision_match = defaultdict(list)
    drift_false_positives = defaultdict(list)
    edit_pairs = (("recursive", "frozen"), ("recipient_evolved", "recipient_initial"),
                  ("recipient_evolved", "recipient_frozen"))
    edit_effects = {f"{left}_vs_{right}": defaultdict(int) for left, right in edit_pairs}
    stage_rows = 0
    comparison_rows = 0
    for seed, cohort in split["episodes"].items():
        assert freeze["development_sha256"][seed] == checksum(root / "develop" / f"seed{seed}.json")
        result = read(root / "qualify" / f"seed{seed}.json")
        assert result["freeze_sha256"] == checksum(root / "freeze.json")
        assert result["test_accessed"] is False
        for left, right in edit_pairs:
            effects = edit_effects[f"{left}_vs_{right}"]
            for a, b in zip(result["arms"][left], result["arms"][right], strict=True):
                assert a["episode_id"] == b["episode_id"] and a["policy_seed"] == b["policy_seed"]
                assert a["policy"]["updates"] == b["policy"]["updates"] == 12
                effects["episodes"] += 1
                effects["episodes_with_score_difference"] += not math.isclose(
                    a["calibrated_accuracy"], b["calibrated_accuracy"], rel_tol=0, abs_tol=1e-12)
                effects["decision_changes"] += sum(x["action_id"] != y["action_id"] for x, y in
                                                    zip(a["eval_cases"], b["eval_cases"], strict=True))
                effects["probe_position_changes"] += sum(x["x"] != y["x"] for x, y in
                                                         zip(a["policy"]["evidence"], b["policy"]["evidence"], strict=True))
        for arm, trials in result["arms"].items():
            group = "recipient" if arm.startswith("recipient_") else "qualification"
            assert [trial["episode_id"] for trial in trials] == cohort[group]
            for trial in trials:
                rows = trial["eval_cases"]
                assert len(rows) == trial["count"] == len(trial["witness"])
                assert trial["probe_cases"] == 12 * freeze["probe_cases_per_batch"]
                assert len(trial["policy"]["evidence"]) == trial["probe_cases"]
                assert all(item["runtime_context_id"] == certificate[0] and item["action_id"] == certificate[1]
                           for item, certificate in zip(rows, trial["witness"], strict=True))
                observed = score(rows)
                assert math.isclose(observed, trial["calibrated_accuracy"], abs_tol=1e-12)
                phases = defaultdict(list)
                for row in rows:
                    phases[row["phase"]].append(row)
                arms[arm].append({phase: score(group) for phase, group in phases.items()})
                change_batch = min(row["batch_number"] for row in rows if row["phase"].startswith("post"))
                revisions = [row[0] + 1 for row in trial["policy"]["revisions"]]
                detected = [batch for batch in revisions if batch >= change_batch]
                drift_false_positives[arm].append(sum(batch < change_batch for batch in revisions))
                if detected:
                    revision_match[arm].append(detected[0] - change_batch)
                comparison_rows += len(rows)
        for stage in result["s12"]["records"]:
            rows = zip(stage["proposal"], stage["executed"], stage["target"], stage["allowed"], stage["masks"], strict=True)
            for packed, executed, target, legal, (support, permission) in rows:
                if executed:
                    assert packed % 2 and packed // 2 == target and legal
                    assert support == 1 << target and permission & support
                stage_rows += 1
    for arm, group in arms.items():
        assert len(group) == document["arms"][arm]["episodes"]
    return {"evaluator_cases_verified": comparison_rows, "s12_requests_checked": stage_rows,
            "editor_effects": edit_effects,
            "arms": {arm: {"calibrated_accuracy_by_phase": {phase: mean(row[phase] for row in group)
                                                             for phase in group[0]},
                            "drift_detection_fraction": len(revision_match[arm]) / len(group),
                            "median_detection_delay_windows": median(revision_match[arm]) if revision_match[arm] else None,
                            "false_revision_count": sum(drift_false_positives[arm])}
                     for arm, group in arms.items()}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.results), indent=2))
