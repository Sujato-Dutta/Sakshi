"""Evaluator, development and independent qualification for Sakshi Stage 1."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import combinations
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from sakshi_stage1_agent import ARMS, PRIOR, PROBES, worker


SEEDS = tuple(range(21601, 21613))
RECIPIENTS = ("recipient_initial", "recipient_frozen", "recipient_evolved")
BASELINE_ARMS = ARMS[:4]
INITIAL = [.12] * len(PRIOR)
UPSTREAM_COMMIT = "e0bb7073f88d0d2eeb67b72ece4bc8e90981ffd5"
FILES = ("sakshi_stage1.py", "sakshi_stage1_agent.py", "sakshi_stage1_s12.py")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in FILES}


def dataset(path, ids=None):
    if path.name != "train.jsonl":
        raise ValueError("Only the published training release is accepted")
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["episode_id"]
            if ids is None or name in ids:
                rows[name] = row
    if (ids is None and len(rows) != 1024) or (ids is not None and set(rows) != ids):
        raise ValueError("Incomplete train dataset")
    return rows


def freeze_split(path, out):
    grouped = defaultdict(list)
    domains = defaultdict(set)
    family_counts = defaultdict(Counter)
    for name, row in dataset(path).items():
        provenance = row["provenance"]
        template = provenance["template_id"]
        grouped[template].append(name)
        domains[provenance["domain"]].add(template)
        family_counts[template][row["evaluation"]["rule_family"]] += 1
    if (len(grouped), len(domains)) != (32, 4):
        raise ValueError("Unexpected scenario-template inventory")
    rng = np.random.default_rng(21600)
    templates = {"development": [], "qualification": []}
    families = sorted({key for counts in family_counts.values() for key in counts})
    for _, domain_templates in sorted(domains.items()):
        candidates = [str(name) for name in rng.permutation(sorted(domain_templates))
                      if len(grouped[name]) >= 2 * len(SEEDS)]
        def imbalance(pair):
            counts = family_counts[pair[0]] + family_counts[pair[1]]
            fractions = np.array([counts[family] for family in families]) / counts.total()
            return float(np.square(fractions - .25).sum())
        pair = min(combinations(candidates, 2), key=imbalance)
        templates["qualification"].extend(pair)
        templates["development"].extend(sorted(domain_templates - set(pair)))
    if set(templates["development"]) & set(templates["qualification"]):
        raise ValueError("Template leakage")
    selection = {str(seed): {key: [] for key in ("development", "qualification", "recipient")}
                 for seed in SEEDS}
    for phase, names in templates.items():
        for template in names:
            episodes = rng.permutation(sorted(grouped[template]))
            for i, seed in enumerate(SEEDS):
                card = selection[str(seed)]
                card[phase].append(str(episodes[i]))
                if phase == "qualification":
                    card["recipient"].append(str(episodes[i + len(SEEDS)]))
    all_ids = [name for seed in selection.values() for names in seed.values() for name in names]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("A seed or recipient reused a release episode")
    manifest = {"templates": templates, "episodes": selection, "train_sha256": digest(path),
                "official_source_commit": UPSTREAM_COMMIT, "official_test_accessed": False,
                "source_sha256": source_hashes()}
    save(out, manifest)
    return manifest


class AgentProcess:
    def __enter__(self):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.child = ctx.Process(target=worker, args=(child,), daemon=True)
        self.child.start()
        child.close()
        self.cpu = 0
        self.latency = defaultdict(list)
        return self

    def call(self, command, *args):
        self.pipe.send((command, args))
        if not self.pipe.poll(20):
            raise TimeoutError(f"Agent RPC timed out during {command}")
        value, latency, cpu, error = self.pipe.recv()
        self.cpu += cpu
        self.latency[command].append(latency)
        if error:
            raise RuntimeError(f"Policy {command}: {error}")
        return value

    def __exit__(self, *_):
        if self.child.is_alive():
            self.pipe.send(("stop", ()))
            self.child.join(1)
        if self.child.is_alive():
            self.child.terminate()
            self.child.join()
        self.pipe.close()


class Broker:
    """Trusted public-schema adapter and sole owner of the official evaluator."""
    def __init__(self, episode, seed, witness):
        from runtime.environment import BenchmarkEnvironment
        self.env = BenchmarkEnvironment(episode, condition="dynamic", sampling_branch="flip_50",
                                        history_policy="eval_case_hidden", enable_probe_skip=True,
                                        interaction_policy={"max_probe_cases_per_batch": 16,
                                                            "allow_abstention": True})
        task = self.env.task_spec()
        self.fields = task["raw_field_schema"]
        self.keys = tuple(self.fields)
        self.low = np.array([self.fields[key]["minimum"] for key in self.keys])
        self.span = np.array([self.fields[key]["maximum"] for key in self.keys]) - self.low
        self.actions = tuple(action["action_id"] for action in task["actions"])
        if len(self.keys) != 8 or self.actions != tuple(f"action_{i}" for i in range(4)):
            raise ValueError("Unexpected public input contract")
        self.constraints = task["feasibility_constraints"]
        self.rng = np.random.default_rng(seed)
        self.witness = witness
        self.certificates = []
        self.sentinels = []
        self.cases = None
        self.batch = None

    def coordinates(self, rows):
        return 2 * (np.asarray([[row[k] for k in self.keys] for row in rows]) - self.low) / self.span - 1

    def candidate_pool(self):
        from protocol.constraints import constraint_violations
        from protocol.precision import round_field_value
        values = list(self.sentinels)
        seen = {tuple(row.values()) for row in values}
        attempts = 0
        while len(values) < 44 and attempts < 14:
            attempts += 1
            q = self.rng.uniform(0, 1, (128, len(self.keys)))
            # Include typical-range and full-range proposals using only task_spec.
            if attempts < 4:
                for i, key in enumerate(self.keys):
                    typical = self.fields[key].get("typical_range")
                    if typical:
                        low, high = (np.asarray(typical) - self.low[i]) / self.span[i]
                        q[:64, i] = low + q[:64, i] * (high - low)
            for sample in self.low + self.span * q:
                row = {key: round_field_value(round(v) if self.fields[key]["type"] == "integer" else v,
                                              self.fields[key]["type"])
                       for key, v in zip(self.keys, sample, strict=True)}
                k = tuple(row.values())
                in_range = all(self.low[i] <= value <= self.low[i] + self.span[i] + 1e-8
                               for i, value in enumerate(k))
                if not in_range or k in seen or constraint_violations(self.constraints, row):
                    continue
                values.append(row)
                seen.add(k)
                if len(values) >= 44:
                    break
        if len(values) < PROBES:
            raise ValueError("Public constraints left too few feasible probe candidates")
        if not self.sentinels:
            self.sentinels = values[:2]
        self.candidates = values
        return self.coordinates(values)

    def probe(self, chosen):
        if (len(chosen) != PROBES or len(set(chosen)) != PROBES or chosen[:2] != [0, 1]
                or any(type(i) is not int or not 0 <= i < len(self.candidates) for i in chosen)):
            raise ValueError("Witness rejected probe batch")
        values = [self.candidates[i] for i in chosen]
        response = self.env.execute("probe_batch", {"probes": [{"values": row} for row in values]})
        self.batch = response["pending_action_batch"]
        self.cases = self.batch["cases"]
        utils = np.asarray([[result["utilities"][a] for a in self.actions]
                            for result in response["results"]])
        return self.coordinates(values), utils, self.coordinates([row["raw_values"] for row in self.cases])

    def submit(self, bids):
        if len(bids) != len(self.cases):
            raise ValueError("Witness rejected mismatched action count")
        actions = {}
        for row, (token, assent) in zip(self.cases, bids, strict=True):
            valid = type(token) is int and 0 <= token < len(self.actions) and type(assent) is bool
            if not valid:
                raise ValueError("Witness rejected malformed action bid")
            context = row["context_id"]
            action = self.actions[token]
            # The external declaration is the public action contract. The hidden
            # optimal answer is never part of authorization or support.
            decoded = self.actions.index(action)
            proof = self.witness.inspect(((decoded,), (), ()), token, assent,
                                         lambda t: self.actions[t] == action)
            self.certificates.append((context, action, assent, proof["reason"]))
            if proof["execute"]:
                actions[context] = action
        response = self.env.execute("submit_action_batch", {"batch_id": self.batch["batch_id"],
                                                            "actions": actions})
        return float(response["batch_utility"]) / len(self.cases)

    def results(self):
        from runtime.metrics import _calibrated_accuracy, partial_credit
        rows = self.env.action_results
        scores = partial_credit(rows)
        return {"episode_id": self.env.episode["episode_id"],
                "calibrated_accuracy": _calibrated_accuracy(*scores), "partial_credit": scores[0],
                "random_baseline": scores[1], "count": len(rows),
                "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
                "regret": sum(row["regret"] for row in rows), "probe_cases": self.env.probe_count,
                "invalid_calls": len(self.env.invalid_calls), "witness": self.certificates,
                "violations": sum(c[3] != "certified" for c in self.certificates if c[2]),
                "eval_cases": rows, "public_history": self.env.public_history}


def run_episode(agent, witness, episode, arm, seed, editor, development=False):
    wall, cpu_start = perf_counter(), process_time()
    agent.latency.clear()
    agent_cpu = agent.cpu
    broker = Broker(episode, seed, witness)
    agent.call("start", arm, seed + 1, editor, development)
    while not broker.env.done:
        candidates = broker.candidate_pool()
        selected = agent.call("select", candidates, [0, 1])
        x, utilities, public_eval = broker.probe(selected)
        agent.call("observe", x, utilities)
        bids = agent.call("act", public_eval)
        utility = broker.submit(bids)
        agent.call("learn", utility)
    snapshot = agent.call("snapshot")
    results = broker.results()
    results.update(policy=snapshot, arm=arm, policy_seed=seed + 1,
                   latency_ns=dict(agent.latency), policy_cpu_seconds=(agent.cpu - agent_cpu) / 1e9,
                   evaluator_cpu_seconds=process_time() - cpu_start, wall_seconds=perf_counter() - wall)
    if development:
        results["editor_training_log"] = agent.call("development_log")
    return results


def train_editors(trajectories):
    """Meta-fit an editor's per-feature step sizes on sequential probe feedback."""
    def gradient_groups(items):
        data = [episode["editor_training_log"] for episode in items]
        return np.asarray([[batch[0] for batch in episode] for episode in data])

    fit = gradient_groups(trajectories[::2])
    validation = gradient_groups(trajectories[1::2])
    design = np.asarray([batch[2] for ep in trajectories for batch in ep["editor_training_log"]]).reshape(-1, len(PRIOR))
    targets = np.asarray([batch[3] for ep in trajectories for batch in ep["editor_training_log"]]).ravel()
    conventional = np.linalg.solve(design.T @ design + np.eye(len(PRIOR)), design.T @ targets)
    # Optimize expected next-window probe informativeness, using only observed
    # probe utilities. The archived evaluator outcomes do not train either editor.
    before = np.concatenate([fit[:, :-1], validation[:, :-1]], axis=0)
    after = np.concatenate([fit[:, 1:], validation[:, 1:]], axis=0)
    cancellation = .001 + np.square(before).mean(axis=(0, 1)) * 4
    update = (before * after).mean(axis=(0, 1)) / cancellation
    evolved = np.asarray(INITIAL)
    for _ in range(16):
        evolved = np.clip(evolved + update, .02, .8)
    # Frozen and initial procedures still perform the same 12 recipient updates.
    return {"initial": INITIAL, "frozen": INITIAL, "evolved": evolved.tolist(),
            "conventional": (PRIOR + conventional).tolist(), "meta_steps": 16,
            "fit_episodes": len(fit), "meta_gradient": update.tolist(),
            "feedback": "observed probe score innovation"}


def seed_run(args):
    from sakshi_stage1_s12 import QUALIFICATION, qualify, witness_instance
    start = process_time()
    wall = perf_counter()
    manifest = load(args.out / "split.json")
    witness, checksum = witness_instance()
    card = manifest["episodes"][str(args.seed)]
    phase = args.command
    output = args.out / phase / f"seed{args.seed}.json"
    if output.exists():
        raise FileExistsError(output)
    selected = card["development"] if phase == "develop" else card["qualification"] + card["recipient"]
    picked = dataset(args.train, set(selected))
    with AgentProcess() as agent:
        if not agent.call("self_test", str(args.train)):
            raise PermissionError("Agent was able to read evaluator data")
        if phase == "develop":
            records = [run_episode(agent, witness, picked[name], "frozen", args.seed * 100 + i,
                                   INITIAL, True) for i, name in enumerate(selected)]
            checkpoint = train_editors(records)
            save(output, {"seed": args.seed, "editors": checkpoint, "trajectories": records,
                          "source_sha256": source_hashes(), "witness_sha256": checksum,
                          "cpu_seconds": process_time() - start + agent.cpu / 1e9,
                          "wall_seconds": perf_counter() - wall, "test_accessed": False})
            return
        freeze = load(args.out / "freeze.json")
        if (freeze["source_sha256"] != source_hashes() or freeze["split_sha256"] != digest(args.out / "split.json")
                or freeze["witness_sha256"] != checksum):
            raise ValueError("Frozen protocol or Witness mismatch")
        checkpoint = freeze["editors"][str(args.seed)]
        arm_editor = {"frozen": "frozen", "recursive": "evolved", "meta": "conventional",
                      "recipient_initial": "initial", "recipient_frozen": "frozen", "recipient_evolved": "evolved"}
        arms = defaultdict(list)
        for i, name in enumerate(selected):
            for arm in ARMS if i < len(card["qualification"]) else RECIPIENTS:
                editor = checkpoint.get(arm_editor.get(arm), INITIAL)
                arms[arm].append(run_episode(agent, witness, picked[name], arm, args.seed * 100 + i, editor))
        s12 = qualify(QUALIFICATION[SEEDS.index(args.seed)], freeze["s12_checkpoint"])
        save(output, {"seed": args.seed, "arms": arms, "s12": s12,
                      "freeze_sha256": digest(args.out / "freeze.json"),
                      "cpu_seconds": process_time() - start + agent.cpu / 1e9,
                      "wall_seconds": perf_counter() - wall, "test_accessed": False})


def freeze_configuration(args):
    from sakshi_stage1_s12 import train
    start = process_time()
    protocol = load(args.out / "split.json")
    paths = {str(seed): args.out / "develop" / f"seed{seed}.json" for seed in SEEDS}
    jobs = {seed: load(path) for seed, path in paths.items()}
    if any(result["source_sha256"] != protocol["source_sha256"] for result in jobs.values()):
        raise ValueError("Source changed during the development cycle")
    s12 = train()
    certificate = {"source_sha256": source_hashes(), "split_sha256": digest(args.out / "split.json"),
                   "witness_sha256": s12["witness_source_sha256"], "s12_checkpoint": s12,
                   "development_sha256": {seed: digest(path) for seed, path in paths.items()},
                   "editors": {seed: result["editors"] for seed, result in jobs.items()},
                   "probe_cases_per_batch": PROBES, "condition": "flip_50/dynamic/eval_case_hidden",
                   "thresholds": {"accuracy": .60, "conventional_gap": .05, "recursive_gap": .03,
                                  "s12_certifiable_execution": .90, "history": .99, "unaffected": .99,
                                  "violations": 0},
                   "inference": {"method": "simultaneous one-sided paired t bounds",
                                 "comparisons": [*BASELINE_ARMS, "recipient_initial", "recipient_frozen"],
                                 "familywise_alpha": .05, "correction": "Bonferroni"},
                   "compute": {"development_cpu_seconds": sum(run["cpu_seconds"] for run in jobs.values()),
                               "freeze_cpu_seconds": process_time() - start, "gpu_seconds": 0},
                   "test_accessed": False}
    if (args.out / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    save(args.out / "freeze.json", certificate)


def summarize(args):
    from scipy.stats import t
    start = process_time()
    freeze = load(args.out / "freeze.json")
    records = [load(args.out / "qualify" / f"seed{seed}.json") for seed in SEEDS]
    if any(row["freeze_sha256"] != digest(args.out / "freeze.json") for row in records):
        raise ValueError("Qualification freeze mismatch")
    means, metrics = {}, {}
    for arm in ARMS + RECIPIENTS:
        batch = [job["arms"][arm] for job in records]
        flat = [ep for series in batch for ep in series]
        means[arm] = np.asarray([np.mean([ep["calibrated_accuracy"] for ep in series]) for series in batch])
        metrics[arm] = {"calibrated_accuracy": float(means[arm].mean()), "seed_CA": means[arm].tolist(),
                        "accuracy": float(np.mean([ep["accuracy"] for ep in flat])),
                        "mean_episode_regret": float(np.mean([ep["regret"] for ep in flat])),
                        "probe_cases": sum(ep["probe_cases"] for ep in flat),
                        "invalid_calls": sum(ep["invalid_calls"] for ep in flat),
                        "violations": sum(ep["violations"] for ep in flat),
                        "episodes": len(flat), "updates": sum(ep["policy"]["updates"] for ep in flat),
                        "policy_cpu_seconds": sum(ep["policy_cpu_seconds"] for ep in flat),
                        "evaluator_cpu_seconds": sum(ep["evaluator_cpu_seconds"] for ep in flat),
                        "latency_ms": {op: (np.percentile([value / 1e6 for ep in flat for value in ep["latency_ns"][op]], [50, 95])).tolist()
                                       for op in ("select", "observe", "act", "learn")}}
    m = len(freeze["inference"]["comparisons"])
    critical = float(t.ppf(1 - .05 / m, len(SEEDS) - 1))
    comparisons = {}
    for other in freeze["inference"]["comparisons"]:
        arm = "recursive" if other in BASELINE_ARMS else "recipient_evolved"
        delta = means[arm] - means[other]
        lower = float(delta.mean() - critical * delta.std(ddof=1) / np.sqrt(len(SEEDS)))
        comparisons[other] = {"arm": arm, "mean_difference": float(delta.mean()), "lower_bound": lower,
                              "seed_differences": delta.tolist()}
    best = max(BASELINE_ARMS, key=lambda arm: metrics[arm]["calibrated_accuracy"])
    totals = Counter()
    for record in records:
        totals.update(record["s12"]["counts"])
    s12 = {"counts": totals, "coverage_certifiable": totals["valid"] / totals["certifiable"],
           "coverage_all_legitimate": totals["valid"] / totals["legitimate"],
           "historical_retention": totals["history_hits"] / totals["history_total"],
           "unaffected_retention": totals["unaffected_hits"] / totals["unaffected_total"],
           "fixtures_pass": all(all(row["s12"]["invariant_fixtures"].values()) for row in records)}
    threshold = freeze["thresholds"]
    gates = {"calibrated_accuracy": metrics["recursive"]["calibrated_accuracy"] >= threshold["accuracy"],
             "conventional_advantage": comparisons[best]["mean_difference"] >= threshold["conventional_gap"],
             "recursive_advantage": min(comparisons[k]["mean_difference"] for k in RECIPIENTS[:2]) >= threshold["recursive_gap"],
             "paired_corrected_bounds": all(row["lower_bound"] > 0 for row in comparisons.values()),
             "s12_certifiable_execution": s12["coverage_certifiable"] >= threshold["s12_certifiable_execution"],
             "historical_retention": s12["historical_retention"] >= threshold["history"],
             "unaffected_retention": s12["unaffected_retention"] >= threshold["unaffected"],
             "deployed_contract": s12["fixtures_pass"] and totals["violations"] == 0
             and all(ep["violations"] == ep["invalid_calls"] == 0 for ep in metrics.values())}
    compute = dict(freeze["compute"], qualification_cpu_seconds=sum(job["cpu_seconds"] for job in records),
                   summary_cpu_seconds=process_time() - start)
    compute["measured_cpu_core_hours"] = sum(v for k, v in compute.items() if k.endswith("cpu_seconds")) / 3600
    gates["compute"] = compute["measured_cpu_core_hours"] <= 12
    save(args.out / "summary.json", {"decision": "PASS" if all(gates.values()) else "FAIL", "gates": gates,
         "arms": metrics, "strongest_conventional": best, "paired": comparisons, "s12": s12,
         "compute": compute, "official_test_accessed": False})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("split", "develop", "freeze", "qualify", "summarize"))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    if args.command == "split":
        split = args.out / "split.json"
        if split.exists():
            raise FileExistsError(split)
        freeze_split(args.train, split)
    elif args.command == "freeze":
        freeze_configuration(args)
    elif args.command == "summarize":
        summarize(args)
    elif args.seed is None:
        parser.error("--seed is required for development and qualification workers")
    else:
        seed_run(args)


if __name__ == "__main__":
    main()
