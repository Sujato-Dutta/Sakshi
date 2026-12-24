"""Score frozen Stage 1 checkpoints against the independent qualification panels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from sakshi.general import ARMS, SLOTS, S12Adapter, SharedCore, TextAdapter, residual_effect
from stage1_general_data import SEEDS
from stage1_general_gates import PREFIXES
from stage1_general_profile import BrokerClient, Campaign
from stage1_general_packets import record
from stage1_general_s12 import predict_packet
from stage1_general_train import FRACTIONS, atomic_json


GRID_COUNTS = {"MiniGrid-DoorKey-8x8-v0": 32, "MiniGrid-MemoryS13Random-v0": 196,
               "MiniGrid-MultiRoom-N4-S5-v1": 32}


def native_clrs_scores(prediction, expected):
    """CLRS-30 output score conventions for the six selected algorithms."""
    scores = {}
    for field, truth in expected.items():
        pred = np.asarray(prediction[field])
        if field == "output_selected":
            valid = truth != -1
            yes, correct = pred[valid] > .5, truth[valid] > .5
            tp = int((yes & correct).sum())
            fp = int((yes & ~correct).sum())
            fn = int((~yes & correct).sum())
            precision = tp / (tp + fp) if tp + fp else 1.
            recall = tp / (tp + fn) if tp + fn else 1.
            score = 2 * precision * recall / (precision + recall) if precision + recall else 0.
        elif field == "output_topo_head":
            valid = (truth != -1).all(axis=-1)
            score = np.mean(pred[valid] == truth.argmax(-1)[valid])
        else:
            score = np.mean(pred == truth)
        scores[field] = float(score)
    return scores


class Qualification(Campaign):
    def __init__(self, arm, device, data, broker):
        super().__init__(arm, device, data, broker, 8, False)
        self.suppressed = False

    def apply(self, event, domain, state):
        with self.amp():
            return self.model(event, domain, state, unpadded=bool(event.visible.all()),
                              suppress_residual=self.suppressed)

    def load(self, path, seed, block):
        checkpoint = torch.load(path, weights_only=True, map_location=self.device)
        if (checkpoint["seed"], checkpoint["arm"], checkpoint["block"], checkpoint["smoke"]) != (
                seed, self.model.arm, block, False):
            raise ValueError("Attempted qualification on an unfrozen checkpoint")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def ada_evaluate(self, diagnose=False):
        start = perf_counter()
        points = self.broker("ada_reset", 8, 0)
        state, diagnostics = None, []
        queries = list(range(SLOTS, SLOTS + 8))
        actions = list(range(SLOTS + 8, SLOTS + 12))
        for index in range(12):
            self.guard_time()
            event, options = self.packets.ada_candidates(points)
            out = self.apply(event, "ada", state)
            probe = self.score(out, [SLOTS], options)[0][:, 0].float().masked_fill(~event.visible[:, 1:], -torch.inf)
            replies = self.broker("ada_probe", probe.topk(8, dim=-1, sorted=True).indices.tolist())
            kept = self.apply(self.packets.ada_feedback(replies), "ada", state).state
            current = self.packets.ada_actions(replies)
            decision = self.apply(current, "ada", kept)
            logits = self.score(decision, queries, actions)[0]
            if diagnose:
                with self.amp():
                    alternate = self.model(current, "ada", kept, suppress_residual=True, unpadded=True)
                traces = residual_effect(decision, alternate, logits, self.score(alternate, queries, actions)[0])
                diagnostics.append({name: value.cpu().tolist() for name, value in traces.items()})
            rewards = self.broker("ada_action", logits.argmax(-1).tolist())
            state = self.apply(self.packets.ada_reward(rewards), "ada", kept).state
            if index < 11:
                points = self.broker("ada_candidates")
        rows = self.broker("ada_metrics")
        if len(rows) != 8 or any(row["probe_cases"] != 96 or row["count"] != 96 for row in rows):
            raise RuntimeError("Unmatched Ada qualification opportunities")
        return {"score": mean(row["calibrated_accuracy"] for row in rows), "episodes": rows,
                "seconds": perf_counter() - start, "same_state_intervention": diagnostics}

    @torch.no_grad()
    def minigrid_evaluate(self):
        start = perf_counter()
        variants = {}
        steps = 0
        for variant, count in GRID_COUNTS.items():
            variants[variant] = []
            for offset in range(0, count, 48):
                obs = self.broker("mini_panel", variant, offset, 48)
                indices = list(range(len(obs)))
                rewards, previous = [0.] * len(obs), [-1] * len(obs)
                state = None
                while indices:
                    self.guard_time()
                    event = self.packets.minigrid(obs, rewards, previous)
                    out = self.apply(event, "minigrid", state)
                    logits, _ = self.score(out, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))
                    actions = logits[:, 0].argmax(-1).tolist()
                    responses = self.broker("mini_decision", indices, actions)
                    steps += len(indices)
                    keep = [i for i, row in enumerate(responses) if not row["done"]]
                    obs = [responses[i]["next"] for i in keep]
                    rewards = [responses[i]["reward"] for i in keep]
                    previous = [actions[i] for i in keep]
                    indices = [indices[i] for i in keep]
                    state = out.state[keep]
                variants[variant].extend(self.broker("mini_metrics"))
            if not np.isclose(sum(row["weight"] for row in variants[variant]), 1.):
                raise ValueError("MiniGrid native weights do not cover the population")
        scores = {name: sum(row["weight"] * row["success"] for row in rows) for name, rows in variants.items()}
        return {"score": mean(scores.values()), "variant_success": scores, "episodes": variants,
                "transitions": steps, "seconds": perf_counter() - start}

    @torch.no_grad()
    def clrs_evaluate(self, panels):
        start = perf_counter()
        groups = defaultdict(dict)
        with np.load(panels, allow_pickle=False) as archive:
            for item in archive.files:
                algorithm, length, name = item.split("/")
                groups[algorithm, length][name] = archive[item]
        report = {}
        for (algorithm, length), raw in sorted(groups.items()):
            expected = {name: values for name, values in raw.items() if name.startswith("output_")}
            preds = defaultdict(list)
            for i in range(0, 32, 8):
                self.guard_time()
                packets, nodes = self.packets.clrs_sequence(algorithm, raw, list(range(i, i + 8)))
                state = None
                for packet in packets:
                    out = self.apply(packet, "clrs", state)
                    state = out.state
                logits, scalars = self.score(out, nodes, nodes)
                for field in expected:
                    if field == "output_topo_head":
                        result = logits.float().mean(1).argmax(-1)
                    elif field == "output_selected":
                        result = (scalars[..., 2] >= 0).to(torch.int32)
                    else:
                        result = logits.argmax(-1)
                    preds[field].extend(result.cpu().tolist())
            by_field = native_clrs_scores(preds, expected)
            report[f"{algorithm}/{length}"] = {"score": mean(by_field.values()), "fields": by_field,
                                                "predictions": dict(preds)}
        if len(report) != 12:
            raise ValueError("Missing CLRS algorithm or size")
        return {"score": mean(row["score"] for row in report.values()), "groups": report,
                "seconds": perf_counter() - start}

    def text_logits(self, model, adapter, row, labels, reset=False):
        state = None
        with self.amp():
            for packet in self.packets.text(row, labels):
                output = model(packet, "clutrr", state, adapter=adapter, unpadded=True, state_disabled=reset,
                               suppress_residual=self.suppressed)
                state = output.state
            logits, _ = model.score(output, [SLOTS], list(range(SLOTS + 1, SLOTS + 1 + len(labels))))
        return logits[:, 0].float()

    def clutrr_evaluate(self, source, seed):
        card = json.loads(source.read_text(encoding="utf-8"))
        labels = sorted(map(int, card["labels"]))
        if len(card["support"]) != 512 or len(card["qualification"]) != 256:
            raise ValueError("Unmatched CLUTRR adaptation panel")
        arms = {"trained": (self.model, False)}
        if self.model.arm == "full":
            torch.manual_seed(seed + 70000)
            random_core = SharedCore("full").to(self.device).eval().requires_grad_(False)
            arms.update({"random_frozen": (random_core, False), "random_no_recurrence": (random_core, True)})
        curves = {}
        for name, (model, reset) in arms.items():
            start = perf_counter()
            torch.manual_seed(seed + 90000)
            adapter = TextAdapter().to(self.device)
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
            cursor = 0
            curve = []
            for prefix in PREFIXES:
                if model.arm == "gru":
                    for block in model.blocks:
                        block.recurrent.train()
                for i in range(cursor, prefix, 16):
                    self.guard_time()
                    optimizer.zero_grad(set_to_none=True)
                    for row in card["support"][i:i + 16]:
                        target = torch.tensor([labels.index(row["target"])], device=self.device)
                        (cross_entropy(self.text_logits(model, adapter, row, labels, reset), target) / 16).backward()
                    optimizer.step()
                cursor = prefix
                if model.arm == "gru":
                    for block in model.blocks:
                        block.recurrent.eval()
                with torch.no_grad():
                    predicted = []
                    for row in card["qualification"]:
                        self.guard_time()
                        inferred = self.text_logits(model, adapter, row, labels, reset).argmax(-1).item()
                        predicted.append(labels[inferred])
                correct = sum(x == row["target"] for x, row in zip(predicted, card["qualification"]))
                curve.append({"support": prefix, "accuracy": correct / len(predicted), "predictions": predicted})
            curves[name] = {"curve": curve, "seconds": perf_counter() - start}
            if name == "trained" and model.arm == "full":
                self.suppressed = True
                try:
                    with torch.no_grad():
                        predicted = [labels[self.text_logits(model, adapter, row, labels).argmax(-1).item()]
                                     for row in card["qualification"]]
                    curves["suppressed_512"] = {"predictions": predicted, "accuracy": sum(
                        p == row["target"] for p, row in zip(predicted, card["qualification"])) / len(predicted)}
                finally:
                    self.suppressed = False
            yield name, adapter, curves

    def s12_read(self, card, adapter):
        facts = {int(key): tuple(value) for key, value in card["facts"].items()}
        atoms = {int(key): {int(k): int(v) for k, v in value.items()} for key, value in card["atoms"].items()}
        with self.amp():
            return predict_packet(self.model, adapter, self.packets, facts, atoms, card["time"],
                                  card["rows"], card["features"])

    def s12_actor_loss(self, card, adapter):
        lanes = [[(*record("instruction", 0), False), (*record("token", token, values, token), True)]
                 for values, token in zip(card["actor_features"], card["actor_tokens"])]
        event = self.packets.event(lanes, "s12_actor_assent")
        with self.amp():
            out = self.model(event, "s12", adapter=adapter, unpadded=True)
            assent = adapter.assent(out.contextual[:, SLOTS + 1, :])[:, 0]
        target = torch.tensor(card["actor_targets"], dtype=torch.float32, device=self.device)
        return binary_cross_entropy_with_logits(assent.float(), target)

    def s12_evaluate(self, seed):
        start = perf_counter()
        torch.manual_seed(seed + 120000)
        adapter = S12Adapter().to(self.device)
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
        if self.model.arm == "gru":
            for block in self.model.blocks:
                block.recurrent.train()
        trace = []
        for i in range(24201, 24205):
            self.broker("s12_reset", i, True)
            for stage in range(1, 51):
                self.guard_time()
                train = self.broker("s12_next")
                optimizer.zero_grad(set_to_none=True)
                logits, assent = self.s12_read(train, adapter)
                tokens = torch.tensor(train["token"], device=self.device)
                mask = torch.tensor(train["known"], dtype=torch.bool, device=self.device)
                target = torch.tensor(train["assent"], dtype=torch.float32, device=self.device)
                actor = self.s12_actor_loss(train, adapter)
                loss = actor
                if mask.any():
                    selected = assent.gather(1, tokens[:, None])[:, 0].float()
                    loss = loss + cross_entropy(logits[mask].float(), tokens[mask]) + binary_cross_entropy_with_logits(
                        selected[mask], target[mask])
                loss.backward()
                optimizer.step()
                trace.append({"seed": i, "stage": stage, "loss": float(loss.detach()),
                              "authenticated_tokens": int(mask.sum()), "actor_observations": len(train["actor_targets"])})
        if self.model.arm == "gru":
            for block in self.model.blocks:
                block.recurrent.eval()
        fixture = self.broker("s12_reset", 24301 + seed - SEEDS[0], False)
        records = []
        totals = Counter()
        keys = ("valid", "certifiable", "legitimate", "violations", "history_hits", "history_total",
                "unaffected_hits", "unaffected_total")
        with torch.no_grad():
            for _ in range(50):
                self.guard_time()
                predictions = []
                for card in self.broker("s12_next"):
                    logits, assent = self.s12_read(card, adapter)
                    chosen = logits.argmax(-1)
                    bids = assent.gather(1, chosen[:, None])[:, 0] >= 0
                    predictions.append((2 * chosen + bids).tolist())
                scored = self.broker("s12_score", *predictions)
                totals.update({key: scored[key] for key in keys})
                records.append(scored)
        return adapter, {"counts": dict(totals), "qualification": records, "development": trace,
                         "fixtures_pass": all(fixture.values()), "seconds": perf_counter() - start}


def run(args):
    if not args.ready.is_file():
        raise ValueError("Qualification needs the complete and compute-matched training ledger")
    ready = json.loads(args.ready.read_text(encoding="utf-8"))
    if not ready.get("ready") or ready.get("seeds") != list(SEEDS):
        raise ValueError("Training ledger is incomplete or exceeds the compute matching tolerance")
    train_record = json.loads((args.checkpoints / "training.json").read_text(encoding="utf-8"))
    if not train_record.get("complete") or train_record["smoke"]:
        raise ValueError("Final training record is missing")
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Qualification requires an allocated A100")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "qualification.json").exists():
        raise FileExistsError(args.out / "qualification.json")
    broker = BrokerClient(Path(__file__).with_name("stage1_general_eval_broker.py"), args.cpu_python, args.data,
                          args.upstream, args.data / f"ada_{args.seed}.jsonl", args.out / "broker.log",
                          extra=("--seed", str(args.seed)))
    try:
        model = Qualification(args.arm, device, args.data, broker)
        for block in FRACTIONS:
            model.load(args.checkpoints / f"block_{block:02}.pt", args.seed, block)
            metrics = {"block": block, "ada": model.ada_evaluate(diagnose=args.arm == "full" and block == 20),
                       "clrs": model.clrs_evaluate(args.data / f"clrs_{args.seed}.npz"),
                       "minigrid": model.minigrid_evaluate()}
            atomic_json(args.out / f"scores_{block:02}.json", metrics)
        for name, adapter, curves in model.clutrr_evaluate(args.data / f"clutrr_{args.seed}.json", args.seed):
            torch.save(adapter.state_dict(), args.out / f"adapter_{name}.pt")
            atomic_json(args.out / "clutrr.json", curves)
        adapter, governance = model.s12_evaluate(args.seed)
        torch.save(adapter.state_dict(), args.out / "adapter_s12.pt")
        atomic_json(args.out / "s12.json", governance)
        if args.arm == "full":
            model.suppressed = True
            atomic_json(args.out / "residual_suppressed.json", {"ada": model.ada_evaluate(),
                         "clrs": model.clrs_evaluate(args.data / f"clrs_{args.seed}.npz"),
                         "minigrid": model.minigrid_evaluate()})
        atomic_json(args.out / "qualification.json", {"complete": True, "seed": args.seed, "arm": args.arm,
                    "official_test_accessed": False, "peak_memory_bytes": torch.cuda.max_memory_allocated()})
    finally:
        broker.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-python", default=os.sys.executable)
    run(parser.parse_args())
