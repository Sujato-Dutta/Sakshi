"""Materialize training-only inputs and qualification manifests without official eval data."""
from argparse import ArgumentParser
from ast import literal_eval
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from struct import unpack
import json
import re
import tarfile

import numpy as np


ALGORITHMS = ("bfs", "dijkstra", "topological_sort", "insertion_sort", "heapsort", "activity_selector")
SEEDS = tuple(range(24101, 24109))
MINIGRID_TRAIN = ("MiniGrid-DoorKey-5x5-v0", "MiniGrid-MemoryS11-v0", "MiniGrid-MultiRoom-N2-S4-v0")
MINIGRID_QUAL = ("MiniGrid-DoorKey-8x8-v0", "MiniGrid-MultiRoom-N4-S5-v1")


def key(role, value):
    return sha256(f"24100:{role}:{value}".encode()).hexdigest()


def seed(role, value):
    return int(key(role, value)[:8], 16)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def varint(buf, pos):
    result = 0
    for shift in range(0, 70, 7):
        byte = buf[pos]
        pos += 1
        result |= (byte & 127) << shift
        if byte < 128:
            return result, pos
    raise ValueError("Invalid varint")


def fields(buf):
    """Read the wire types used by a TensorFlow Example."""
    pos = 0
    while pos < len(buf):
        field, pos = varint(buf, pos)
        number, wire = divmod(field, 8)
        if wire == 0:
            data, pos = varint(buf, pos)
        elif wire == 2:
            size, pos = varint(buf, pos)
            data, pos = buf[pos:pos + size], pos + size
        elif wire == 5:
            data, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"Unsupported Example wire type {wire}")
        yield number, data


def tensor_feature(buf, metadata):
    kind, listing = next(fields(buf))
    if kind == 2:
        array = np.frombuffer(b"".join(data for _, data in fields(listing)), dtype="<f4")
    elif kind == 3:
        packed = b"".join(data for _, data in fields(listing))
        values, pos = [], 0
        while pos < len(packed):
            value, pos = varint(packed, pos)
            values.append(value if value < 2**63 else value - 2**64)
        array = np.asarray(values, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported feature kind {kind}")
    return array.reshape(tuple(map(int, metadata["shape"]["dimensions"])))


def read_records(stream, spec):
    while header := stream.read(12):
        size = unpack("<Q", header[:8])[0]
        record = stream.read(size)
        if len(record) != size or len(stream.read(4)) != 4:
            raise ValueError("Truncated TFRecord")
        outer = next(fields(record))[1]
        features = {}
        for _, entry in fields(outer):
            feature = dict(fields(entry))
            name = feature[1].decode()
            if name in spec:
                features[name] = tensor_feature(feature[2], spec[name]["tensor"])
        if set(features) != set(spec):
            raise ValueError("A raw CLRS input or output is missing")
        yield features


def clrs_manifest(archive, out):
    data = {}
    manifest = {"source": "CLRS30_v1.0.0", "official_evaluation_accessed": False, "algorithms": {}}
    with tarfile.open(archive) as release:
        for algorithm in ALGORITHMS:
            basename = f"clrs_dataset/{algorithm}_train/1.0.0"
            raw = json.load(release.extractfile(basename + "/features.json"))["featuresDict"]["features"]
            spec = {name: feature for name, feature in raw.items() if name.startswith(("input_", "output_"))}
            with release.extractfile(basename + "/clrs_dataset-train.tfrecord-00000-of-00001") as stream:
                rows = list(read_records(stream, spec))
            if len(rows) != 1000:
                raise ValueError(f"Expected 1000 canonical train trajectories for {algorithm}")
            ids = sorted(range(len(rows)), key=lambda i: key("clrs-development", f"{algorithm}:{i}"))
            for name in spec:
                data[f"{algorithm}/{name}"] = np.stack([rows[i][name] for i in ids[100:]])
            manifest["algorithms"][algorithm] = {
                "training_record_ids": ids[100:], "development_record_ids": ids[:100],
                "qualification_sampler_seeds": {str(s): {str(length): seed("clrs-qualification", f"{algorithm}:{s}:{length}")
                                                          for length in (32, 64)} for s in SEEDS},
                "qualification_examples_per_size_per_seed": 32,
            }
    np.savez_compressed(out / "clrs_profile.npz", **data)
    write(out / "clrs_manifest.json", manifest)


def native_sampler(source):
    import sys
    from types import ModuleType

    # Use the official pure sampler directly, avoiding the training framework
    # imports in the public package initializer. The sampler path below is
    # NumPy/JAX only. Probing uses TensorFlow solely as a type check here.
    authorized_source = source.resolve() / "clrs"
    namespace = ModuleType("clrs")
    namespace.__path__ = [str(authorized_source)]
    if "clrs" in sys.modules or "tensorflow" in sys.modules:
        raise RuntimeError("Use a fresh CPU process for sampler validation")
    sys.modules["clrs"] = namespace
    type_only_tensorflow = ModuleType("tensorflow")
    type_only_tensorflow.Tensor = type("UnusedTensorFlowTensor", (), {})
    sys.modules["tensorflow"] = type_only_tensorflow
    from clrs._src import samplers
    return samplers


def input_digest(algorithm, length, trajectories, index):
    digest = sha256(f"{algorithm}:{length}".encode())
    for series in sorted(trajectories, key=lambda entry: entry.name):
        digest.update(series.name.encode())
        digest.update(np.asarray(series.data[index], dtype="<f4").tobytes())
    return digest.hexdigest()


def validate_generated_clrs(out, source):
    """Hash fresh official-sampler inputs without retaining any evaluation labels."""
    authorized_source = source.resolve() / "clrs"
    samplers = native_sampler(source)

    filename = out / "clrs_manifest.json"
    manifest = json.loads(filename.read_text(encoding="utf-8"))
    manifest["sampler_source_sha256"] = {name: sha256((authorized_source / "_src" / name).read_bytes()).hexdigest()
                                          for name in ("samplers.py", "probing.py", "specs.py")}
    seen = set()
    for algorithm in ALGORITHMS:
        group = manifest["algorithms"][algorithm]
        identities = {}
        for model_seed, lengths in group["qualification_sampler_seeds"].items():
            identities[model_seed] = {}
            for length, raw_seed in lengths.items():
                accepted = []
                for attempt in range(8):
                    sample_seed = raw_seed if attempt == 0 else seed("clrs-replacement", f"{raw_seed}:{attempt}")
                    sampler, _ = samplers.build_sampler(algorithm, seed=sample_seed, length=int(length), num_samples=32)
                    trajectories = sampler.next().features.inputs
                    for i in range(32):
                        identifier = input_digest(algorithm, length, trajectories, i)
                        if identifier not in seen:
                            seen.add(identifier)
                            accepted.append({"seed": sample_seed, "index": i, "input_sha256": identifier})
                        if len(accepted) == 32:
                            break
                    if len(accepted) == 32:
                        break
                if len(accepted) != 32:
                    raise ValueError(f"Could not generate distinct CLRS cases: {algorithm} {model_seed} {length}")
                identities[model_seed][length] = accepted
        group["qualification_inputs"] = identities
    assert len(seen) == 3072
    manifest["qualification_inputs_validated"] = len(seen)
    write(filename, manifest)


def clutrr_manifest(source, out):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pools = defaultdict(list)
    seen, seen_ids = set(), set()
    labels = {}
    by_id = {}
    for row in rows:
        if row["task_split"] != "train" or row["id"] in seen_ids:
            raise ValueError("CLUTRR source must contain distinct training rows only")
        seen_ids.add(row["id"])
        query = literal_eval(row["query"])
        names = {}
        text = row["story"].lower()
        surface = re.sub(r"\[[^\]]+\]", "[person]", text)
        canonical = re.sub(r"\[[^\]]+\]", lambda m: str(names.setdefault(m[0], len(names))), text)
        query_identity = tuple(names.get(f"[{name.lower()}]", -1) for name in query)
        identity = " ".join(canonical.split()), query_identity
        if identity in seen:
            continue
        seen.add(identity)
        proof = key("clutrr-proof", row["f_comb"])
        template = key("clutrr-template", " ".join(surface.split()))
        is_support = lambda digest: int(digest, 16) * 100 < 55 * 2**256
        label = int(row["target"])
        prior = labels.setdefault(label, row["target_text"])
        if prior != row["target_text"]:
            raise ValueError("Inconsistent relation schema")
        if is_support(proof) != is_support(template):
            continue
        group = "support" if is_support(proof) else "qualification"
        pools[group, row["task_name"]].append(row["id"])
        by_id[row["id"]] = {"story": row["story"], "query": query, "target": label}
    manifest = {"train_sha256": sha256(source.read_bytes()).hexdigest(), "labels": labels,
                "official_evaluation_accessed": False, "seeds": {}, "pool_sizes": {}}
    tasks = sorted({task for _, task in pools})
    training_ids, qualification_ids = set(), set()
    for i, model_seed in enumerate(SEEDS):
        support, holdout = [], []
        for j, task in enumerate(tasks):
            n_train, n_test = (171, 171, 170)[j], (86, 85, 85)[j]
            source_ids = pools["support", task]
            candidates = pools["qualification", task]
            if len(source_ids) < n_train or len(candidates) < n_test * len(SEEDS):
                raise ValueError(f"CLUTRR group holdout is undersized at {task}")
            support.extend(sorted(source_ids, key=lambda ep: key("clutrr-support", f"{model_seed}:{ep}"))[:n_train])
            ordered = sorted(candidates, key=lambda ep: key("clutrr-qualification", ep))
            holdout.extend(ordered[i * n_test:(i + 1) * n_test])
        support.sort(key=lambda ep: key("clutrr-prefix", f"{model_seed}:{ep}"))
        training_ids.update(support)
        if qualification_ids.intersection(holdout):
            raise ValueError("CLUTRR recipient blocks overlap")
        qualification_ids.update(holdout)
        manifest["seeds"][str(model_seed)] = {"support": support, "qualification": holdout}
    if training_ids & qualification_ids:
        raise ValueError("CLUTRR group split leaked")
    for (role, task), pool in sorted(pools.items()):
        manifest["pool_sizes"][f"{role}/{task}"] = len(pool)
    write(out / "clutrr_manifest.json", manifest)
    # Profile adaptation and scoring on distinct support-only stories. The GPU
    # package never contains qualification transcripts or result labels.
    first = manifest["seeds"][str(SEEDS[0])]["support"]
    write(out / "clutrr_profile.json", {"labels": labels, "training_only": True,
                                        "fit": [by_id[i] for i in first[:384]],
                                        "score": [by_id[i] for i in first[384:]]})


def memory_reset(env, end, start, start_key, upper_key):
    raw = env.unwrapped
    ints = iter((end, start))
    choices = iter((0 if start_key else 1, 1 if upper_key else 0))

    def integer(low, high):
        value = next(ints)
        assert low <= value < high
        return value

    raw._rand_int = integer
    raw._rand_elem = lambda sequence: sequence[next(choices)]
    try:
        observation = env.reset(seed=0)
    finally:
        del raw._rand_int
        del raw._rand_elem
    assert next(ints, None) is None and next(choices, None) is None
    return observation


def layout_key(env):
    raw = env.unwrapped
    return sha256(raw.grid.encode().tobytes() + repr((tuple(map(int, raw.agent_pos)), raw.agent_dir)).encode()).hexdigest()


def minigrid_manifest(out):
    import gymnasium as gym
    import minigrid  # Registers the official environment IDs.

    manifest = {"version": version("minigrid"), "training_reset_seeds": {}, "qualification_reset_seeds": {}}
    for name in MINIGRID_TRAIN:
        manifest["training_reset_seeds"][name] = [seed("minigrid-training", f"{name}:{i}") for i in range(512)]
    env = gym.make("MiniGrid-MemoryS13Random-v0")
    cases = []
    for end in range(4, 11):
        for start in range(1, end + 1):
            for start_key in (False, True):
                for upper_key in (False, True):
                    memory_reset(env, end, start, start_key, upper_key)
                    cases.append({"hallway_end": end, "start_column": start, "start_key": start_key,
                                  "upper_key": upper_key, "weight": [1, 28 * end], "layout": layout_key(env)})
    env.close()
    assert len({case["layout"] for case in cases}) == len(cases) == 196
    assert sum(Fraction(*case["weight"]) for case in cases) == 1
    manifest["memory_shared_across_model_seeds"] = cases
    for name in MINIGRID_QUAL:
        env = gym.make(name)
        used = set()
        groups = {}
        for model_seed in SEEDS:
            accepted = []
            for i in range(4096):
                candidate = seed("minigrid-qualification", f"{name}:{model_seed}:{i}")
                env.reset(seed=candidate)
                identity = layout_key(env)
                if identity not in used:
                    used.add(identity)
                    accepted.append({"seed": candidate, "layout": identity})
                if len(accepted) == 32:
                    break
            if len(accepted) != 32:
                raise ValueError(f"Insufficient unique layouts in {name}")
            groups[str(model_seed)] = accepted
        env.close()
        manifest["qualification_reset_seeds"][name] = groups
    write(out / "minigrid_manifest.json", manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("clrs", "clrs_generated", "clutrr", "minigrid"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.partition == "clrs":
        clrs_manifest(args.directory / "inputs/clrs_release.tar.gz", args.directory)
    elif args.partition == "clrs_generated":
        validate_generated_clrs(args.directory, args.directory / "inputs/clrs_source")
    elif args.partition == "clutrr":
        clutrr_manifest(args.directory / "inputs/clutrr_train.csv", args.directory)
    else:
        minigrid_manifest(args.directory)
