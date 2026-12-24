"""Project the frozen workload from completed training-only A100 records."""
from argparse import ArgumentParser
from math import floor
from pathlib import Path
import json


ARMS = ("full", "no_revision", "observation_only", "transformer", "looped", "gru")
TARGET = {"ada_episodes": 160, "clrs_presentations": 12000, "minigrid_steps": 60000}
RUN_RESERVE = 0.28 * 3600


def workload(row):
    counts = row["counts"]
    time = row["time_seconds"]
    rate = {
        "ada_environment": time["ada_environment"] / counts["ada_episodes"],
        "ada_rollout": time["ada_rollout_policy"] / counts["ada_episodes"],
        "ada_update": time["ada_optimizer"] / (counts["ada_optimization_windows"] / 12),
        "clrs_update": time["clrs_optimizer"] / counts["clrs_training_presentations"],
        "minigrid_environment": time["minigrid_environment"] / counts["minigrid_transitions"],
        "minigrid_rollout": time["minigrid_rollout_policy"] / counts["minigrid_transitions"],
        "minigrid_update": time["minigrid_optimizer"] / counts["minigrid_optimization_transitions"],
    }
    per_example = {"ada_episodes": rate["ada_environment"] + rate["ada_rollout"] + rate["ada_update"],
                   "clrs_presentations": rate["clrs_update"],
                   "minigrid_steps": rate["minigrid_environment"] + rate["minigrid_rollout"] + rate["minigrid_update"]}
    projected = {name: per_example[name] * n for name, n in TARGET.items()}
    score = {"ada_rollout_seconds_per_episode": rate["ada_environment"] + rate["ada_rollout"],
             "clrs_seconds_per_presentation": time["clrs_scoring_forward"] / counts["clrs_scoring_presentations"],
             "minigrid_seconds_per_transition": rate["minigrid_environment"] + rate["minigrid_rollout"],
             "clutrr_seconds_per_scored_story": time["clutrr_trained_route_scoring"] / counts["clutrr_trained_route_score_examples"],
             "clutrr_seconds_per_fit_story": time["clutrr_trained_route_fit"] / counts["clutrr_trained_route_fit_examples"]}
    return {"measured_seconds_per_unit": rate, "projected_seconds_by_domain": projected,
            "projected_training_seconds": sum(projected.values()), "scoring_rates": score,
            "peak_allocated_gib": row["peak_allocated_bytes"] / 2**30,
            "peak_reserved_gib": row["peak_reserved_bytes"] / 2**30,
            "precision": row["precision"], "profile_counts": counts}


def project(root, wall, devices):
    results = {}
    for arm in ARMS:
        row = json.loads((root / f"{arm}.json").read_text(encoding="utf-8"))
        if row["arm"] != arm or row["smoke"] or "A100" not in row["device"] or row["staging"] != "training_only":
            raise ValueError(f"Unqualified profile record for {arm}")
        results[arm] = workload(row)
    slowest = max(value["projected_training_seconds"] for value in results.values())
    # Reserve capacity for a single concurrent job lane's initialization,
    # mixed-task mixing, data checkpointing, and unmatched tail batches.
    margin = .15
    factor = min(1., RUN_RESERVE * (1 - margin) / slowest)
    common = {"ada_episodes": max(8, 8 * floor(160 * factor / 8)),
              "clrs_presentations": max(48, 48 * floor(12000 * factor / 48)),
              "minigrid_steps": max(128, 128 * floor(60000 * factor / 128))}
    candidate_max = max(sum(value["projected_seconds_by_domain"][name] * common[name] / original
                            for name, original in TARGET.items()) for value in results.values())
    # Profiles time one replay pass per acquired window. More passes must be
    # verified against the remaining budget and exposure/compute match.
    return {"arms": results, "profile_reserved_a100_hours": wall * devices / 3600,
            "original_target_per_seed": TARGET, "slowest_arm_seconds_at_target": slowest,
            "run_reserve_seconds": RUN_RESERVE, "one_pass_timing_floor_fits": candidate_max <= RUN_RESERVE,
            "target_fits_with_15pct_margin_on_single_replay": factor == 1.,
            "proposed_common_exposure_ceiling_per_seed": common,
            "one_pass_ceiling_slowest_arm_seconds": candidate_max,
            "planned_training_reserve_a100_hours": len(ARMS) * 8 * RUN_RESERVE / 3600,
            "training_launch_authorized_by_this_projection": False,
            "notes": ["Timing projection measures a single replay pass per interactive rollout.",
                      "Per-arm training FLOP matching, end-to-end qualification scoring and full trainer scheduling are separate review checks."]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--elapsed-seconds", required=True, type=int)
    parser.add_argument("--devices", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(project(args.results, args.elapsed_seconds, args.devices), indent=2)
                           + "\n", encoding="utf-8")
