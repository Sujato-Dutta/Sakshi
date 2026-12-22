"""Regenerate S10 checkpoint scores from held-out recipients and saved optimizers."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch

from sakshi_s5 import load_supplied
from s5_evidence import GroundedWitness
from s10_worlds import DOMAINS
from sakshi_s10 import PREDICTIVE, assessment, learn_target, tracks


def replay(root, seeds):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    witness = GroundedWitness(load_supplied()[0])
    differences = []
    checked = Counter()
    for seed in seeds:
        ledger = Counter()
        expected = json.loads((root/f"seed{seed}.json").read_text(encoding="utf-8"))
        snapshots = torch.load(root/f"seed{seed}_checkpoints.pt", weights_only=True, map_location="cpu")
        for domain in DOMAINS:
            recipient = learn_target(seed,domain,witness,ledger,47)
            for age in (0,50):
                saved = snapshots[f"{domain}_{age}"]
                arms = tracks(saved["full"]["editor"],seed)
                for name, track in arms.items():
                    track.weights = saved[name]["editor"]
                    if name in PREDICTIVE:
                        for m, parameters in zip(track.predictor.models, saved[name]["predictors"], strict=True):
                            m.load_state_dict(parameters)
                observed = assessment(seed+5,domain,age,arms,recipient,witness,ledger)
                for left,right in zip(observed,expected["domains"][domain]["checks"][str(age)],strict=True):
                    for arm in arms:
                        for metric in ("learning","nonlinear","predicted","uncertainty","edit_norm"):
                            a, b = left["arms"][arm][metric],right["arms"][arm][metric]
                            if a is None and b is None:
                                continue
                            checked[metric] += int(np.asarray(a).size)
                            if not np.allclose(a,b,rtol=1e-3,atol=3e-4):
                                differences.append({"seed":seed,"family":domain,"generation":age,"target":left["target"],
                                                    "arm":arm,"metric":metric,"replayed":a,"recorded":b})
    return {"seeds":seeds,"checked_values":dict(checked),"differences":differences}


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--seed",type=int,nargs="+",default=[17001,17012])
    args=cli.parse_args()
    out=replay(args.directory,args.seed)
    (args.directory/"checkpoint_replay.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"checked":out["checked_values"],"mismatches":len(out["differences"])},indent=2))
    if out["differences"]:
        raise SystemExit(1)
