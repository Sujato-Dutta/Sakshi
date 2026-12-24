"""Materialize evaluator-only files from the frozen Stage 1 manifests."""
from argparse import ArgumentParser
from ast import literal_eval
from collections import defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from stage1_general_data import ALGORITHMS, SEEDS, input_digest, native_sampler, write


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clrs(data, out):
    manifest = read(data / "clrs_manifest.json")
    source = data / "inputs/clrs_source"
    for name, digest in manifest["sampler_source_sha256"].items():
        if sha256((source / "clrs/_src" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen CLRS source differs: {name}")
    samplers = native_sampler(source)
    for model_seed in SEEDS:
        examples = {}
        for algorithm in ALGORITHMS:
            group = manifest["algorithms"][algorithm]["qualification_inputs"][str(model_seed)]
            for length, items in group.items():
                outputs = defaultdict(list)
                inputs = defaultdict(list)
                cache = {}
                for item in items:
                    seed, pos = item["seed"], item["index"]
                    if seed not in cache:
                        sampler, _ = samplers.build_sampler(algorithm, seed=seed, length=int(length), num_samples=32)
                        cache[seed] = sampler.next()
                    sample = cache[seed]
                    if input_digest(algorithm, length, sample.features.inputs, pos) != item["input_sha256"]:
                        raise ValueError("CLRS runtime input differs from the frozen manifest")
                    for point in sample.features.inputs:
                        inputs[point.name].append(np.asarray(point.data[pos]))
                    for point in sample.outputs:
                        outputs[point.name].append(np.asarray(point.data[pos]))
                for role, records in (("input", inputs), ("output", outputs)):
                    for name, values in records.items():
                        examples[f"{algorithm}/{length}/{role}_{name}"] = np.stack(values)
        np.savez_compressed(out / f"clrs_{model_seed}.npz", **examples)


def ada(data, out):
    manifest = read(data / "ada_partitions.json")
    source = data.parent / "stage1/train.jsonl"
    with source.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != manifest["train_sha256"]:
            raise ValueError("Frozen Ada source differs")
    requested = {name for ids in manifest["qualification_episodes_by_seed"].values() for name in ids}
    held = {}
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            episode = json.loads(line)
            if episode["episode_id"] in requested:
                held[episode["episode_id"]] = line
    if set(held) != requested:
        raise ValueError("Ada qualification population incomplete")
    for seed, ids in manifest["qualification_episodes_by_seed"].items():
        path = out / f"ada_{seed}.jsonl"
        path.write_text("".join(held[episode] for episode in ids), encoding="utf-8", newline="\n")


def clutrr(data, out):
    manifest = read(data / "clutrr_manifest.json")
    source = data / "inputs/clutrr_train.csv"
    if sha256(source.read_bytes()).hexdigest() != manifest["train_sha256"]:
        raise ValueError("Frozen CLUTRR source differs")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        full = {row["id"]: {"story": row["story"], "query": literal_eval(row["query"]), "target": int(row["target"])}
                for row in csv.DictReader(stream) if row["task_split"] == "train"}
    for seed, parts in manifest["seeds"].items():
        write(out / f"clutrr_{seed}.json", {"labels": manifest["labels"],
                                           **{role: [full[i] for i in names] for role, names in parts.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=("ada", "clrs", "clutrr"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"ada": ada, "clrs": clrs, "clutrr": clutrr}[args.domain](args.data, args.output)
