"""Reconstruct checkpoint learner scores from serialized S9 optimizers and fresh seeds."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from s5_evidence import GroundedWitness
from sakshi_s5 import load_supplied
from sakshi_s9 import ARMS, edit_target, j_task, make, target_bank, target_gradient
from s9_worlds import DOMAINS


def similar(observed, expected):
    return math.isclose(observed, expected, abs_tol=2e-4, rel_tol=2e-4)


def replay(path, seeds):
    module, _ = load_supplied()
    witness = GroundedWitness(module)
    checked, differences = Counter(), []
    for seed in seeds:
        cards = json.loads((path/f"seed{seed}.json").read_text(encoding="utf-8"))
        snapshots = torch.load(path/f"seed{seed}_optimizers.pt", weights_only=True, map_location="cpu")
        for domain in DOMAINS:
            lineage = cards["domains"][domain]["checkpoints"]
            selected_ages = {entry["age"] for entry in (lineage[0], lineage[-1])}
            target = target_bank(seed+720, domain, witness, checked)[0]
            gradient_task = make(seed, domain, 3, 79, witness)
            edit_eval = make(seed, domain, 3, 82, witness, variant=0)
            loss, g = target_gradient(target, gradient_task, checked)
            task = make(seed, domain, 4, 70, witness, variant=1)
            for card in lineage:
                age = card["age"]
                if age not in selected_ages:
                    continue
                for arm in (ARMS[0], ARMS[5]):
                    if arm.role == "A_adamw":
                        arm = replace(arm, lr=cards["adamw_calibration"][domain]["rate"])
                    phi = snapshots[domain][age][arm.role]
                    _, _, _, curves, _ = j_task(phi, task, arm, checked, steps=10, stream=710, collect=True)
                    expected = card["arms"][arm.role]["fresh_learner"][0]["curve"]
                    for step in ("1","5","10"):
                        observed, reference = curves[step]["quality"], expected[step]["quality"]
                        if not similar(observed, reference):
                            differences.append([seed,domain,age,arm.role,step,observed,reference])
                        checked["learner_scores"] += 1
                    if arm.role != "A_adamw":
                        edited, _, _, _ = edit_target(phi,target,g,loss,checked,arm)
                        _, _, _, edited_curves, _ = j_task(edited,edit_eval,ARMS[3],checked,
                                                          steps=10,stream=993,collect=True)
                        expected = card["arms"][arm.role]["editing"][0]["edited_teaching"]
                        for step in ("1","5","10"):
                            observed, reference = edited_curves[step]["quality"], expected[step]["quality"]
                            if not similar(observed,reference):
                                differences.append([seed,domain,age,arm.role,"edited-"+step,observed,reference])
                            checked["edited_teaching_scores"] += 1
    return {"checked": dict(checked), "seeds": seeds, "differences": differences}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", nargs="+", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(args.run,args.seed)
    (args.run/"checkpoint_replay.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)
    if result["differences"]:
        raise SystemExit(1)
