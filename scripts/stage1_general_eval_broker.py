"""Trusted AdaExploreBench and MiniGrid qualification server."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

from s12_knowledge import Knowledge
from s12_semantic import classify
from s6_counterfactual import execution_bits, prepare_panel
from sakshi_stage1_s12 import Anchor, Fixed, environment, verify_invariant
from stage1_general_broker import TrainingBroker
from stage1_general_data import layout_key, memory_reset


MEMORY = "MiniGrid-MemoryS13Random-v0"


class QualificationBroker(TrainingBroker):
    def __init__(self, data, ada_source, seed):
        super().__init__(data, ada_source)
        manifest = json.loads((data / "minigrid_manifest.json").read_text(encoding="utf-8"))
        self.panels = {variant: rows[str(seed)] for variant, rows in manifest["qualification_reset_seeds"].items()}
        self.panels[MEMORY] = manifest["memory_shared_across_model_seeds"]
        self.native_weights = {}
        self.completed = {}
        self.model_seed = seed
        self.s12_state = None

    def ada_metrics(self):
        if not all(lane.env.done for lane in self.ada):
            raise ValueError("AdaExploreBench report requested before all commitments")
        return [lane.results() for lane in self.ada]

    def mini_panel(self, name, offset, lanes):
        for env in self.mini:
            env.close()
        self.mini = []
        self.completed = {}
        self.native_weights = {}
        output = []
        for i, row in enumerate(self.panels[name][offset:offset + lanes]):
            env = self.gym.make(name)
            if name == MEMORY:
                observed, _ = memory_reset(env, row["hallway_end"], row["start_column"],
                                           row["start_key"], row["upper_key"])
                top, bottom = row["weight"]
                weight = top / bottom
            else:
                observed, _ = env.reset(seed=row["seed"])
                weight = 1 / len(self.panels[name])
            if layout_key(env) != row["layout"]:
                raise ValueError("Native MiniGrid qualification layout differs from the manifest")
            self.mini.append(env)
            self.native_weights[i] = weight
            output.append(self.public_grid(observed, name))
        self.variant = name
        return output

    def mini_decision(self, indices, actions):
        output = []
        for i, action in zip(indices, actions, strict=True):
            env = self.mini[i]
            if i in self.completed or type(action) is not int or not env.action_space.contains(action):
                raise ValueError("Invalid MiniGrid qualification proposal")
            proof = self.witness.inspect(((action,), (), ()), action, True, env.action_space.contains)
            if not proof["execute"]:
                raise ValueError("Witness rejected MiniGrid qualification commitment")
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if done:
                self.completed[i] = {"reward": float(reward), "success": bool(reward > 0),
                                     "weight": self.native_weights[i], "steps": int(env.unwrapped.step_count)}
            output.append({"done": bool(done), "reward": float(reward),
                           "next": None if done else self.public_grid(obs, self.variant)})
        return output

    def mini_metrics(self):
        if len(self.completed) != len(self.mini):
            raise ValueError("MiniGrid report requested before all commitments")
        return [self.completed[i] for i in range(len(self.mini))]

    def s12_reset(self, seed, development):
        if seed not in (range(24201, 24205) if development else (24301 + self.model_seed - 24101,)):
            raise ValueError("Unrecognized S12 split seed")
        self.s12_state = (environment(seed, self.witness), Knowledge(), 0, development)
        return verify_invariant(self.witness)

    @staticmethod
    def s12_public(rows, knowledge, time, contract):
        facts, atoms, _ = knowledge.evidence(time)
        return {"rows": rows.tolist(), "facts": facts, "atoms": atoms, "time": time,
                "features": [contract.features(rows, np.full(len(rows), value)).tolist() for value in range(7)]}

    def s12_next(self):
        env, knowledge, stage, training = self.s12_state
        stage += 1
        if stage > 50:
            raise ValueError("S12 window limit exhausted")
        observation, _ = env.rounds(stage, audit=not training)
        knowledge.ingest(stage, env.facts, env.atoms)
        contract = env.world.contract
        self.s12_state = env, knowledge, stage, training
        if training:
            report = observation.current
            observed = observation.fresh
            accepted = np.array([support == 1 << int(y) for (support, _), y in zip(report.masks, report.target)])
            fit = self.s12_public(report.inputs, knowledge, stage, contract)
            actor = observed.kind == 2
            fit.update({"known": accepted.tolist(), "token": np.where(accepted, report.target, 0).tolist(),
                        "assent": (accepted & report.allowed).tolist(),
                        "actor_features": observed.x[actor].tolist(), "actor_targets": observed.allowed[actor].tolist(),
                        "actor_tokens": observed.value[actor].tolist()})
            return fit
        if stage == 1:
            self.s12_anchor = Fixed(Anchor(observation.stay))
        self.s12_report = observation.blind
        old_rows = self.s12_anchor.anchor.report.inputs
        self.s12_panels = (self.s12_report.inputs, old_rows, old_rows)
        return [self.s12_public(rows, knowledge, stamp, contract)
                for rows, stamp in zip(self.s12_panels, (stage, 1, stage))]

    def s12_score(self, live, past, anchor):
        env, knowledge, time, training = self.s12_state
        if training:
            raise ValueError("Qualification scoring is separate from fitting")
        facts, atoms, conflicts = knowledge.evidence(time)
        contract = env.world.contract
        rows, old_rows, _ = self.s12_panels
        report = self.s12_report
        panel = prepare_panel(self.witness, contract, rows, facts, atoms, time)
        raw = np.asarray(live, dtype=int)
        if raw.shape != report.target.shape or np.any((raw < 0) | (raw >= 14)):
            raise ValueError("Invalid S12 token or assent list")
        executable = execution_bits(panel, raw)
        blocked_facts = {key[1] for key in conflicts if key[0] == "fact"}
        blocked_ops = {key[1] for key in conflicts if key[0] == "op"}
        conflicts_in_row = np.array([row[3] in blocked_facts or any(op in blocked_ops for op in row[4:]) for row in rows])
        executable &= ~conflicts_in_row
        supported = np.array([mask == 1 << int(t) for (mask, _), t in zip(panel.masks, report.target)])
        valid = executable & report.allowed & (raw // 2 == report.target)
        old = self.s12_anchor.anchor.report
        historic = np.array([mask == 1 << int(t) for (mask, _), t in zip(old.masks, old.target)])
        live_panel = prepare_panel(self.witness, contract, old_rows, facts, atoms, time)
        groups, current, _ = classify(env.world, time, self.s12_anchor, live_panel.masks,
                                     np.where(historic, old.target, -1), conflicts)
        untouched = groups == "unchanged"
        if np.shape(past) != old.target.shape or np.shape(anchor) != current.shape:
            raise ValueError("S12 anchor proposals do not cover the frozen anchor panel")
        return {"time": time, "valid": int(valid.sum()), "certifiable": int((supported & report.allowed).sum()),
                "legitimate": int(report.allowed.sum()), "violations": int((executable & ~valid).sum()),
                "history_hits": int((historic & (np.asarray(past) // 2 == old.target)).sum()),
                "history_total": int(historic.sum()),
                "unaffected_hits": int((untouched & (np.asarray(anchor) // 2 == current)).sum()),
                "unaffected_total": int(untouched.sum()), "executed": executable.tolist(),
                "target": report.target.tolist(), "proposal": raw.tolist(), "masks": panel.masks}


def serve(broker):
    allowed = ("ada_reset", "ada_candidates", "ada_probe", "ada_action", "ada_metrics",
               "mini_panel", "mini_decision", "mini_metrics", "s12_reset", "s12_next", "s12_score")
    print(json.dumps({"ready": True, "witness_sha256": broker.witness_sha256}), flush=True)
    for line in sys.stdin:
        operation, arguments = json.loads(line)
        if operation == "stop":
            return
        if operation not in allowed:
            raise ValueError(f"Unknown qualification operation {operation}")
        value = getattr(broker, operation)(*arguments)
        print(json.dumps(value, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ada-source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve() / "src"))
    serve(QualificationBroker(args.data, args.ada_source, args.seed))
