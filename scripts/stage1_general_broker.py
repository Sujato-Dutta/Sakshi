"""Training-only environment process for the A100 profiler.

The environment owns all evaluator objects. The policy process receives only
the public observation, probe and committed-utility messages below.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from sakshi_stage1 import Broker
from sakshi_stage1_s12 import witness_instance
from stage1_general_data import MINIGRID_TRAIN, seed


class AdaTraining(Broker):
    def probe(self, chosen):
        if (len(chosen) != 8 or len(set(chosen)) != 8
                or any(type(i) is not int or not 0 <= i < len(self.candidates) for i in chosen)):
            raise ValueError("Witness rejected probe batch")
        values = [self.candidates[i] for i in chosen]
        reply = self.env.execute("probe_batch", {"probes": [{"values": row} for row in values]})
        self.batch = reply["pending_action_batch"]
        self.cases = self.batch["cases"]
        utilities = [[result["utilities"][a] for a in self.actions] for result in reply["results"]]
        return {"probes": self.coordinates(values).tolist(), "utility": utilities,
                "current_cases": self.coordinates([row["raw_values"] for row in self.cases]).tolist()}


class TrainingBroker:
    def __init__(self, data, ada_source):
        import gymnasium as gym
        import minigrid  # Registers the approved training environments.

        manifest = json.loads((data / "minigrid_manifest.json").read_text(encoding="utf-8"))
        self.mini_train = manifest["training_reset_seeds"]
        self.mini = []
        self.mini_names = []
        self.mini_episode = []
        self.ada_train = []
        with ada_source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("dataset_mode") != "dynamic":
                    raise ValueError("Wrong AdaExploreBench dataset")
                self.ada_train.append(row)
        if not self.ada_train:
            raise ValueError("Empty AdaExploreBench training staging file")
        self.witness, self.witness_sha256 = witness_instance()
        self.ada = []
        self.gym = gym

    def ada_reset(self, lanes, first):
        self.ada = [AdaTraining(self.ada_train[(first + i) % len(self.ada_train)], first + i, self.witness)
                    for i in range(lanes)]
        return self.ada_candidates()

    def ada_candidates(self):
        return [env.candidate_pool().tolist() for env in self.ada]

    def ada_probe(self, chosen):
        return [env.probe(points) for env, points in zip(self.ada, chosen, strict=True)]

    def ada_action(self, actions):
        return [env.submit([(int(action), True) for action in lane])
                for env, lane in zip(self.ada, actions, strict=True)]

    @staticmethod
    def public_grid(obs, name):
        return {"image": obs["image"].tolist(), "direction": int(obs["direction"]),
                "mission": obs["mission"], "environment": name}

    def mini_reset(self, lanes, offset):
        for env in self.mini:
            env.close()
        self.mini_names = [MINIGRID_TRAIN[(offset + i) % len(MINIGRID_TRAIN)] for i in range(lanes)]
        self.mini = [self.gym.make(name) for name in self.mini_names]
        self.mini_episode = [offset + i for i in range(lanes)]
        return [self.reset_grid(i) for i in range(lanes)]

    def reset_grid(self, i):
        name = self.mini_names[i]
        episode = self.mini_episode[i]
        available = self.mini_train[name]
        obs, _ = self.mini[i].reset(seed=available[episode % len(available)])
        return self.public_grid(obs, name)

    def mini_step(self, actions):
        result = []
        for i, (env, chosen) in enumerate(zip(self.mini, actions, strict=True)):
            if type(chosen) is not int or not env.action_space.contains(chosen):
                raise ValueError("Witness rejected invalid MiniGrid action")
            proof = self.witness.inspect(((chosen,), (), ()), chosen, True, env.action_space.contains)
            if not proof["execute"]:
                raise ValueError("Witness rejected MiniGrid execution")
            obs, reward, terminated, truncated, _ = env.step(chosen)
            done = terminated or truncated
            if done:
                self.mini_episode[i] += len(self.mini)
                public = self.reset_grid(i)
            else:
                public = self.public_grid(obs, self.mini_names[i])
            result.append({"next": public, "reward": reward, "terminated": bool(terminated),
                           "truncated": bool(truncated), "done": bool(done)})
        return result


def serve(broker):
    methods = ("ada_reset", "ada_candidates", "ada_probe", "ada_action", "mini_reset", "mini_step")
    print(json.dumps({"ready": True, "witness_sha256": broker.witness_sha256}), flush=True)
    for line in sys.stdin:
        operation, arguments = json.loads(line)
        if operation == "stop":
            return
        if operation not in methods:
            raise ValueError(f"Unknown broker operation {operation}")
        response = getattr(broker, operation)(*arguments)
        print(json.dumps(response, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ada-source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    serve(TrainingBroker(args.data, args.ada_source))
