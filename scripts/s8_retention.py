"""Replay promoted learners to score fixed historical tasks and validate selected predictions."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import numpy as np

from s5_evidence import GroundedWitness
from sakshi_s5 import load_supplied
from s8_campaign import Budget, train
from s8_graph import Graph, LEARNER
from s8_report import load
from s8_worlds import DOMAINS, Environment


CHECKPOINTS = (5, 10, 15, 20, 25)


def accuracy(env, report, raw, keep):
    if report.masks:
        card = env.score(report, raw)
        deployed = np.asarray(card["deployed"])
        return float(np.mean((deployed[keep]//2 == report.target[keep]) &
                             (deployed[keep] % 2 == report.allowed[keep])))
    return float(np.mean(raw[keep]//2 == report.target[keep]))


def run(path):
    module, _ = load_supplied()
    witness = GroundedWitness(module)
    output = {}
    start = process_time()
    replayed = 0
    for domain in DOMAINS:
        output[domain] = []
        for file in sorted(path.glob(f"development_{domain}_*.json.gz")):
            data = load(file)
            seed = data["seed"]
            rounds = data["rounds"]
            env = Environment(domain, seed, 30, witness, data["width"])
            states = {name: (env.initial.copy(), LEARNER) for name in rounds}
            accum = {name: {} for name in rounds}
            held = {}
            meter = Budget()
            for stage in range(1, 31):
                current, _ = env.rounds(stage)
                if stage in CHECKPOINTS:
                    panel = current.blind
                    keep = panel.groups == 2
                    if env.world is not None:
                        stable = np.logical_and.reduce([env.world.answer(panel.inputs, tick) == panel.target
                                                       for tick in range(stage, 31)])
                        keep &= stable
                    if keep.any():
                        held[stage] = (panel, keep)
                for name, rows in rounds.items():
                    row = rows[stage-1]
                    old, _ = states[name]
                    graph = Graph.restore(row["slate"][row["selected"]]["graphs"]["learner"])
                    state, trace = train(old, graph, current, seed, stage, 201, meter)
                    assert trace == row["slate"][row["selected"]]["current_trace"]
                    assert env.predict(state, current.blind, graph).tolist() == row["audit"]["raw"]
                    replayed += 1
                    for age, (panel, keep) in held.items():
                        value = accuracy(env, panel, env.predict(state, panel, graph), keep)
                        accum[name].setdefault(age, []).append(value)
                    states[name] = (state, graph)
            outcomes = {}
            for name, trajectories in accum.items():
                outcomes[name] = {
                    "backward_transfer": float(np.mean([v[-1]-v[0] for v in trajectories.values()])),
                    "forgetting": float(np.mean([max(v)-v[-1] for v in trajectories.values()])),
                    "trajectories": trajectories,
                }
            output[domain].append({"seed": seed, "held_case_counts": {k: int(v[1].sum()) for k, v in held.items()},
                                "arms": outcomes})
        print(f"Fixed-task recovery checked for {domain}", flush=True)
    assert replayed == 6480
    return {"development_rounds_replayed": replayed, "cpu_seconds": process_time()-start,
            "checkpoints": CHECKPOINTS, "domains": output}


def main():
    import json
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = run(args.run)
    (args.run/"fixed_task_retention.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(result["development_rounds_replayed"], result["cpu_seconds"], flush=True)


if __name__ == "__main__":
    main()
