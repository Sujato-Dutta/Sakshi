"""Verify the final training cohort and open the Stage 1 scoring stage."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from stage1_general_gates import SEEDS


ARMS = ("full", "no_revision", "observation_only", "transformer", "looped", "gru")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze(root):
    cards = {}
    maximum_gap = 0.
    for seed in SEEDS:
        peer = root / f"seed-{seed}"
        receipt = peer / "training.sha256"
        for line in receipt.read_text(encoding="utf-8").splitlines():
            expected, name = line.split(maxsplit=1)
            if digest(peer / name) != expected:
                raise ValueError(f"Frozen training checksum mismatch for {seed}/{name}")
        by_arm = {}
        for arm in ARMS:
            filename = peer / arm / "training.json"
            result = json.loads(filename.read_text(encoding="utf-8"))
            if (result["complete"], result["seed"], result["arm"], result["blocks"], result["smoke"],
                    result["official_test_accessed"]) != (True, seed, arm, 20, False, False):
                raise ValueError(f"Incomplete final training for {seed}/{arm}")
            counts = result["counts"]
            if (counts["ada_episodes"], counts["clrs_training_presentations"], counts["minigrid_transitions"]) != (160, 12000, 60000):
                raise ValueError(f"Exposure mismatch for {seed}/{arm}")
            by_arm[arm] = result["training_flop_estimate"]
        gap = max(by_arm.values()) / min(by_arm.values()) - 1
        cards[seed] = {"flops": by_arm, "fractional_gap": gap, "receipt": digest(receipt)}
        maximum_gap = max(maximum_gap, gap)
    return {"ready": maximum_gap <= .05, "seeds": list(SEEDS), "largest_fractional_match_gap": maximum_gap,
            "by_seed": cards, "official_evaluation_accessed": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.root)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    if not result["ready"]:
        raise SystemExit("Training compute match differs by more than 5%; qualification remains sealed")
