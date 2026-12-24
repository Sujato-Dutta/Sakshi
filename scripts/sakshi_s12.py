"""S12 independent per-seed run. Existing confirmation banks are never read."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from s5_evidence import GroundedWitness
from sakshi_s5 import load_supplied
from sakshi_s9 import SEEDS,dump
from s12_knowledge import authority_protocol
from s12_language import protocol
from s12_procedures import FAMILIES,drive
from s12_semantic import replay


def run(seed,archive,out,smoke,maximum):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    began,wall=process_time(),perf_counter()
    ledger=Counter()
    module,digest=load_supplied()
    original=archive/f"seed{seed}.json"
    frozen_weights=archive/f"seed{seed}_checkpoints.pt"
    snapshot=torch.load(frozen_weights,weights_only=True,map_location="cpu")
    original_rows=json.loads(original.read_text(encoding="utf-8"))
    if original_rows["smoke"] or original_rows["confirmation_accessed"]:
        raise ValueError("Use a completed S11 development seed")
    checks=authority_protocol()|protocol()
    changes=18 if smoke else 50
    semantic=replay(seed,GroundedWitness(module),original_rows["governance"],snapshot,ledger,3 if smoke else changes)
    print(f"{seed} S11 replay and protection comparison complete",flush=True)
    measurements={}
    procedures={}
    for family in FAMILIES:
        if process_time()-began>maximum:
            raise TimeoutError("Per-worker CPU limit")
        own,result,cards=drive(seed,family,changes)
        measurements[family]={"development":own,"recipient_checkpoints":result}
        procedures[family]=cards
        print(seed,family,flush=True)
        dump(out/f"seed{seed}_progress.json",{"families":list(measurements),"cpu_seconds":process_time()-began})
    refs={p.name:sha256(p.read_bytes()).hexdigest() for p in (original,frozen_weights)}
    dump(out/f"seed{seed}_procedures.json",procedures)
    dump(out/f"seed{seed}.json",{"seed":seed,"smoke":smoke,"changes":changes,"complete":True,
          "instruction":semantic,"procedures":measurements,"input_sha256":refs,
          "semantic_checks":checks,"witness_source_sha256":digest,"ledger":dict(ledger),
          "cpu_seconds":process_time()-began,"wall_seconds":perf_counter()-wall,
          "confirmation_accessed":False})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu-limit",type=int,default=2160)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/f"seed{args.seed}.json").exists():
        raise SystemExit("Seed output already exists")
    run(args.seed,args.archive,args.output,args.smoke,args.cpu_limit)
