"""Train one final Stage 1 checkpoint lineage on the locked training inputs."""
from argparse import ArgumentParser
from collections import defaultdict
from math import cos, pi
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np
import torch
from torch.distributions import Categorical

from sakshi.general import ARMS, SLOTS, WIDTH
from stage1_general_data import ALGORITHMS, SEEDS
from stage1_general_profile import BrokerClient, Campaign


BLOCKS = 20
LANES = 8
EXTRA = dict(full=2, no_revision=2, observation_only=2, transformer=16, looped=0, gru=17)
FRACTIONS = (0, 5, 10, 15, 20)


def packet_flops(arm, n):
    d, l = WIDTH, SLOTS + n
    revises = arm in ARMS[:3]
    passes = 5 if revises or arm == "looped" else 3
    if arm == "gru":
        h = d // 2
        block = l * (12 * (d * h + h * h) + 4 * d * 1696)
    else:
        block = 8 * l * d * d + 4 * l * l * d + 4 * l * d * (1536 if revises else 1792)
    forecast = 4 * d * d * (n + SLOTS + 1) + 4 * n * (SLOTS + 1) * d + 8 * n * d * d
    revision = 2 * n * d * d + 6 * SLOTS * d * d if revises else 0
    return passes * block + forecast + revision + 4 * 64 * d * n


def passes_for(arm, block):
    extra = EXTRA[arm]
    return 1 + ((block + 1) * extra // BLOCKS - block * extra // BLOCKS)


def atomic_json(path, row):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


class FinalTraining(Campaign):
    def __init__(self, arm, device, data, broker, seed, smoke):
        torch.manual_seed(seed)
        super().__init__(arm, device, data, broker, 2 if smoke else LANES, smoke)
        self.seed = seed
        self.flops = 0
        self.updates = 0
        self.max_updates = BLOCKS + EXTRA[arm]
        self.optimization_log = []
        self.rollout_state = None
        self.mini_observations = None
        self.mini_rewards = [0.] * self.lanes
        self.mini_previous = [-1] * self.lanes
        self.rng = np.random.default_rng(seed)
        self.algorithms = defaultdict(dict)
        with np.load(data / "clrs_profile.npz", allow_pickle=False) as source:
            for field in source.files:
                algorithm, name = field.split("/")
                self.algorithms[algorithm][name] = source[field]
        if set(self.algorithms) != set(ALGORITHMS) or any(len(v["input_pos"]) != 900 for v in self.algorithms.values()):
            raise ValueError("Unexpected canonical CLRS training partition")
        self.samples = {name: np.concatenate([self.rng.permutation(900) for _ in range(3)]) for name in ALGORITHMS}

    def apply(self, event, domain, state):
        multiplier = 3 if torch.is_grad_enabled() else 1
        self.flops += multiplier * event.payload.shape[0] * packet_flops(self.model.arm, event.payload.shape[1])
        return super().apply(event, domain, state)

    def action(self, event, state):
        with torch.no_grad():
            out = self.apply(event, "minigrid", state)
            logits, values = self.score(out, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))
        return out, logits[:, 0].float(), values[:, 0, 0].float()

    def mini_rollout(self, steps):
        if self.mini_observations is None:
            self.mini_observations = self.clock("minigrid_environment", self.broker, "mini_reset", self.lanes,
                                                (self.seed - SEEDS[0]) * 53)
        state = self.rollout_state
        start = None if state is None else state.detach()
        track = []
        for _ in range(steps):
            self.guard_time()
            event = self.packets.minigrid(self.mini_observations, self.mini_rewards, self.mini_previous)
            out, logits, value = self.action(event, state)
            distribution = Categorical(logits=logits, validate_args=False)
            action = distribution.sample()
            decisions = action.tolist()
            reply = self.clock("minigrid_environment", self.broker, "mini_step", decisions)
            done = torch.tensor([row["done"] for row in reply], dtype=torch.bool, device=self.device)
            reward = torch.tensor([row["reward"] for row in reply], device=self.device)
            self.mini_previous = [-1 if row["done"] else a for row, a in zip(reply, decisions)]
            self.mini_rewards = [0. if row["done"] else row["reward"] for row in reply]
            self.mini_observations = [row["next"] for row in reply]
            state = torch.where(done[:, None, None], self.model.initial(self.lanes).detach(), out.state)
            track.append((event, action, distribution.log_prob(action), value, done, reward))
        self.rollout_state = state
        self.count["minigrid_transitions"] += steps * self.lanes
        horizon = self.packets.minigrid(self.mini_observations, self.mini_rewards, self.mini_previous)
        return track, start, self.action(horizon, state)[2]

    def clrs_batches(self, block):
        per_algorithm = 4 if self.smoke else 100
        first = block * per_algorithm
        for i in range(0, per_algorithm, self.lanes):
            for algorithm in ALGORITHMS:
                sample_ids = self.samples[algorithm][first + i:first + min(i + self.lanes, per_algorithm)]
                yield algorithm, sample_ids.tolist()

    def block(self, index):
        ada_offset = (self.seed - SEEDS[0]) * 53 + index * self.lanes
        ada = self.ada_rollout(ada_offset, 2 if self.smoke else 12)
        grid_steps = 2 if self.smoke else 375
        grid = [self.mini_rollout(min(16, grid_steps - at)) for at in range(0, grid_steps, 16)]
        graphs = list(self.clrs_batches(index))
        graph_count = sum(len(ids) for _, ids in graphs)
        self.count["clrs_training_presentations"] += graph_count
        passes = 1 if self.smoke else passes_for(self.model.arm, index)
        for _ in range(passes):
            self.guard_time()
            self.optimizer.zero_grad(set_to_none=True)
            ada_loss = self.ada_objective(ada)
            (ada_loss / 3).backward()
            acc = {"ada": float(ada_loss.detach()), "clrs": 0., "minigrid": 0.}
            for algorithm, ids in graphs:
                self.guard_time()
                loss = self.clrs_objective(algorithm, self.algorithms[algorithm], ids)
                weight = len(ids) / graph_count
                (loss * (weight / 3)).backward()
                acc["clrs"] += float(loss.detach()) * weight
            for track, state, horizon in grid:
                self.guard_time()
                loss = self.mini_objective(track, state, horizon)
                weight = len(track) / grid_steps
                (loss * (weight / 3)).backward()
                acc["minigrid"] += float(loss.detach()) * weight
            warmup = max(1, round(.05 * self.max_updates))
            if self.updates < warmup:
                scale = (self.updates + 1) / warmup
            else:
                scale = .5 * (1 + cos(pi * (self.updates - warmup) / (self.max_updates - warmup)))
            lr = 3e-4 * scale
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            self.optimization_log.append({"block": index + 1, "update": self.updates,
                                          "losses": acc, "learning_rate": lr, "gradient_norm": float(norm)})


def checkpoint(run, root, block):
    target = root / f"block_{block:02}.pt"
    temp = target.with_suffix(".tmp")
    torch.save({"seed": run.seed, "arm": run.model.arm, "block": block, "smoke": run.smoke,
                "state_dict": {key: value.detach().cpu() for key, value in run.model.state_dict().items()}}, temp)
    temp.replace(target)


def run(args):
    device = torch.device(args.device)
    if args.device != "cpu" and (not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(device)):
        raise RuntimeError("Final GPU training requires an available A100")
    if args.device == "cpu" and not args.smoke:
        raise ValueError("CPU execution is limited to the integration fixture")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "block_00.pt").exists():
        raise FileExistsError(args.out / "block_00.pt")
    torch.set_num_threads(1)
    start = perf_counter()
    broker = BrokerClient(Path(__file__).with_name("stage1_general_broker.py"), args.cpu_python, args.data,
                          args.upstream, args.data / "ada_core_train.jsonl", args.out / "broker.log")
    try:
        trainer = FinalTraining(args.arm, device, args.data, broker, args.seed, args.smoke)
        checkpoint(trainer, args.out, 0)
        blocks = 1 if args.smoke else BLOCKS
        for index in range(blocks):
            trainer.block(index)
            item = {"arm": args.arm, "seed": args.seed, "blocks": index + 1, "smoke": args.smoke,
                    "training_flop_estimate": trainer.flops, "elapsed_seconds": perf_counter() - start,
                    "counts": dict(trainer.count), "updates": trainer.optimization_log,
                    "training_only": True, "official_test_accessed": False}
            if index + 1 in FRACTIONS or args.smoke:
                checkpoint(trainer, args.out, index + 1)
            atomic_json(args.out / "progress.json", item)
            print(json.dumps({k: item[k] for k in ("arm", "seed", "blocks", "elapsed_seconds")}), flush=True)
        if not args.smoke:
            counts = trainer.count
            if (counts["ada_episodes"], counts["clrs_training_presentations"], counts["minigrid_transitions"]) != (160, 12000, 60000):
                raise ValueError("The core did not receive its frozen exposures")
        item.update(complete=True, precision="amp_bf16" if device.type == "cuda" and args.arm != "gru" else "fp32",
                    peak_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                    witness=broker.metadata)
        atomic_json(args.out / "training.json", item)
    finally:
        broker.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--cpu-python", default=os.sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
