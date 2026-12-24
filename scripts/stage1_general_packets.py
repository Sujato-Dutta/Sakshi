"""Public modality encoders for the training-only profiler."""
from functools import lru_cache
from hashlib import sha256

import numpy as np
import torch

from sakshi.general import Event, FEATURES, WIDTH, SLOTS


@lru_cache(maxsize=4096)
def codes(value):
    return (np.frombuffer(sha256(str(value).encode()).digest(), dtype=np.uint8).astype(np.float32) / 127.5) - 1


def record(role, position, values=(), identity=0):
    x = np.zeros(FEATURES, dtype=np.float32)
    schema = np.zeros_like(x)
    schema[:8] = codes(role)[:8]
    schema[8:16] = np.sin((position + 1) * np.exp(-np.arange(8) / 2))
    schema[16:24] = codes(identity)[:8]
    x[:] = schema
    x[24:24 + len(values)] = values
    return x, schema


class Packets:
    def __init__(self, device):
        self.device = device
        rng = np.random.default_rng(24100)
        self.target_matrix = torch.tensor(rng.choice((-1., 1.), (FEATURES, WIDTH)).astype(np.float32) / 8,
                                          device=device)
        self.hist = {}

    def event(self, lanes, role, byte_ids=None):
        n = max(map(len, lanes))
        if not 0 < n <= 128:
            raise ValueError(f"Invalid packet size {n}")
        self.hist.setdefault(role, {})[n] = self.hist.get(role, {}).get(n, 0) + len(lanes)
        x = np.zeros((len(lanes), n, FEATURES), np.float32)
        q = np.zeros_like(x)
        mask = np.zeros(x.shape[:2], bool)
        valid = np.zeros_like(mask)
        for i, lane in enumerate(lanes):
            for j, (payload, schema, observable) in enumerate(lane):
                x[i, j], q[i, j], mask[i, j], valid[i, j] = payload, schema, True, observable
        tensor = torch.from_numpy(x).to(self.device)
        layout = torch.from_numpy(q).to(self.device)
        target = (tensor - layout) @ self.target_matrix
        tokens = None if byte_ids is None else torch.tensor(byte_ids, device=self.device)
        return Event(tensor, layout, target, torch.from_numpy(mask).to(self.device),
                     torch.from_numpy(valid).to(self.device), tokens)

    def ada_candidates(self, points):
        size = max(map(len, points))
        lanes = [[(*record("request", 0), False)] + [(*record("probe_candidate", i, p), False)
                                                    for i, p in enumerate(row)] for row in points]
        return self.event(lanes, "ada_candidates"), list(range(SLOTS + 1, SLOTS + size + 1))

    def ada_feedback(self, replies):
        actions = [(*record("action", i, identity=i), False) for i in range(4)]
        lanes = [[(*record("probe_feedback", i, point + utility), True)
                  for i, (point, utility) in enumerate(zip(reply["probes"], reply["utility"]))] + actions
                 for reply in replies]
        return self.event(lanes, "ada_probe")

    def ada_actions(self, replies):
        options = [(*record("action", i, identity=i), False) for i in range(4)]
        lanes = [[(*record("decision_case", i, case), True)
                  for i, case in enumerate(reply["current_cases"])] + options for reply in replies]
        return self.event(lanes, "ada_ephemeral")

    def ada_reward(self, rewards):
        return self.event([[(*record("aggregate_reward", 0, [reward]), True)] for reward in rewards], "ada_reward")

    def minigrid(self, observations, previous_rewards, previous_actions=None):
        lanes = []
        if previous_actions is None:
            previous_actions = [-1] * len(observations)
        for obs, reward, action in zip(observations, previous_rewards, previous_actions):
            row = [(*record("decision", 0, [obs["direction"] / 3, reward, action / 6], obs["mission"]), True)]
            row.extend((*record("image_cell", 7 * y + x, np.asarray(cell, dtype=np.float32) / (10., 6., 3.)), True)
                       for y, strip in enumerate(obs["image"]) for x, cell in enumerate(strip))
            row.extend((*record("action", i, identity=i), False) for i in range(7))
            lanes.append(row)
        return self.event(lanes, "minigrid")

    def clrs_records(self, algorithm, variables, ids):
        names = sorted(name for name in variables if name.startswith("input_"))
        n = variables["input_pos"].shape[-1]
        lanes = []
        for sample in ids:
            row = []
            for i in range(n):
                rows = [variables[name][sample, i].reshape(-1) for name in names]
                if all(len(values) == 1 for values in rows):
                    values = [float(item[0]) for item in rows]
                    row.append((*record("vertex", i, values, algorithm), True))
                    continue
                node = [float(item[0]) for item in rows if len(item) == 1]
                row.append((*record("vertex", i, node, algorithm), True))
                for name, values in zip(names, rows):
                    if len(values) > 1:
                        for j in range(0, len(values), 32):
                            row.append((*record(f"edge_row:{name}", i, values[j:j+32], j), True))
            lanes.append(row)
        stride = len(lanes[0]) // n
        return lanes, n, stride

    def clrs(self, algorithm, variables, ids):
        lanes, n, stride = self.clrs_records(algorithm, variables, ids)
        indices = list(range(SLOTS, SLOTS + n * stride, stride))
        return self.event(lanes, "clrs"), indices

    def clrs_sequence(self, algorithm, variables, ids):
        """Stream larger graphs losslessly and expose all node candidates at readout."""
        lanes, n, stride = self.clrs_records(algorithm, variables, ids)
        if n * stride <= 128:
            return [self.event(lanes, "clrs")], list(range(SLOTS, SLOTS + n * stride, stride))
        packets = [self.event([row[i:i + 128] for row in lanes], "clrs_observe")
                   for i in range(0, n * stride, 128)]
        packets.append(self.event([row[::stride] for row in lanes], "clrs_readout"))
        return packets, list(range(SLOTS, SLOTS + n))

    def text(self, row, label_ids):
        story = row["story"].encode("utf-8")
        query = " | ".join(row["query"]).encode("utf-8")
        values = list(story) + [257] + list(query)
        packets = []
        for start in range(0, len(values), 96):
            chunk = values[start:start + 96]
            features = [(*record("byte", start + i, [value / 259]), True) for i, value in enumerate(chunk)]
            packets.append(self.event([features], "clutrr_text", [chunk]))
        candidates = [(*record("relation", i, identity=label), False) for i, label in enumerate(label_ids)]
        packets.append(self.event([[(*record("relation_query", 0), False)] + candidates], "clutrr_readout",
                                  [[258] + [259] * len(candidates)]))
        return packets
