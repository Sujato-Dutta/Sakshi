"""Matched clone, propose, evaluate, promote, and audit operations for S8."""

from collections import Counter
from dataclasses import dataclass
from time import process_time

import numpy as np

from s8_graph import EDITOR, FIXED, LEARNER, Editor
from s8_worlds import Batch, count, join, rng
from s6_counterfactual import execution_bits


@dataclass(frozen=True)
class Arm:
    name: str
    learner_edits: bool = True
    improver_edits: bool = False
    meta_edits: bool = False
    fit: bool = False
    fixed_editor: bool = False
    random: bool = False
    parameter_only: bool = False
    gate: bool = True
    shuffle: bool = False


ARMS = (
    Arm("A_conventional", learner_edits=False),
    Arm("B_meta", fit=True, parameter_only=True),
    Arm("C_fixed_search", random=True),
    Arm("D_frozen_improver"),
    Arm("E_frozen_editor", improver_edits=True, fixed_editor=True, fit=True),
    Arm("F_unrestricted", improver_edits=True, fit=True, gate=False),
    Arm("G_full", improver_edits=True, fit=True),
    Arm("H_shuffled", improver_edits=True, fit=True, shuffle=True),
)
DEPTHS = (ARMS[0], ARMS[3], ARMS[6], Arm("depth3", improver_edits=True, meta_edits=True, fit=True))
SLOTS = 4
TOLERANCE = 0.05
EXAMPLES = 18
TRAIN_LIMIT = 3


@dataclass
class State:
    learner: object
    graph: object
    improver: Editor
    meta: Editor
    origin: Editor

    @classmethod
    def initial(cls, learner, seed, arm):
        initial = Editor.initial(seed, FIXED if arm.random else EDITOR)
        return cls(learner.copy(), LEARNER, initial, Editor.initial(seed+91), initial.copy())

    def graphs(self):
        return {"learner": self.graph.snapshot(), "improver": self.improver.snapshot(),
                "meta": self.meta.snapshot()}


class Budget:
    def __init__(self):
        self.counters = Counter()
        self.started = process_time()

    def predict(self, env, state, panel, graph):
        self.counters.update(predictions=len(panel.target), predictor_calls=1,
                             predictor_example_passes=2*len(panel.target),
                             predictor_parameter_rows=2*len(panel.target)*sum(a.size for a in state.arrays()))
        return env.predict(state, panel, graph)

    def compare(self, env, panel, old, new, supplied, protected=False):
        self.counters.update(paired_requests=int((panel.groups == 2).sum()) if protected else len(old))
        return env.compare(panel, old, new, supplied, protected)

    def snapshot(self):
        return dict(self.counters, cpu_seconds=process_time()-self.started)


def train(start, graph, episode, seed, stage, stream, meter):
    state = start.copy()
    fresh = episode.fresh
    old = state.memory if state.memory is not None else episode.default_replay.take(np.arange(48))
    rand = rng(seed, stage, stream)
    traces = []
    parameters = sum(a.size for a in state.arrays())
    meter.counters.update(learner_branches=1, reserved_updates=TRAIN_LIMIT,
                          reserved_training_parameter_rows=TRAIN_LIMIT*EXAMPLES*parameters,
                          reserved_learner_nodes=TRAIN_LIMIT*9)
    for step in range(TRAIN_LIMIT):
        fresh_loss, old_loss = state.model.losses(fresh), state.model.losses(old)
        fresh_ids = rand.random(count(fresh))
        old_ids = rand.random(count(old))
        meter.counters.update(loss_evaluations=count(fresh)+count(old), optimizer_examples=EXAMPLES,
                              optimizer_parameter_rows=EXAMPLES*parameters,
                              loss_parameter_rows=(count(fresh)+count(old))*parameters,
                              nodes=len(graph.nodes))
        selected = []
        def op(name, value, *args):
            if name == "neutral":
                return fresh_ids
            if name == "uncertainty":
                return fresh_ids-value*np.tanh(fresh_loss)
            if name == "disagreement":
                return fresh_ids-value*np.abs(np.tanh(fresh_loss)-np.tanh(old_loss.mean()))
            if name == "information":
                return fresh_ids-value*np.tanh(fresh_loss)*(1-np.tanh(fresh_loss))
            if name in ("recency", "surprise", "interference", "deficiency"):
                rank, = args
                modifier = {
                    "recency": -.33*np.linspace(0, 1, len(old_ids)),
                    "surprise": -np.tanh(old_loss),
                    "interference": np.tanh(old_loss),
                    "deficiency": -np.abs(np.tanh(old_loss)-np.tanh(fresh_loss.mean())),
                }[name]
                old_n = int(np.rint(3+4*value))
                new_ids = np.argsort(rank, kind="stable")[:EXAMPLES-old_n]
                replay_ids = np.argsort(old_ids+value*modifier, kind="stable")[:old_n]
                selected.append({"fresh": new_ids.tolist(), "replay": replay_ids.tolist()})
                return join(fresh.take(new_ids), old.take(replay_ids))
            if name == "augment":
                batch, = args
                ids = np.roll(np.arange(count(batch)), max(1, int(4*value)))
                ids[:3] = ids[3:6]
                return batch.take(ids)
            if name == "interleave":
                a, b = args
                return join(a.take(np.arange(0, EXAMPLES, 2)), b.take(np.arange(1, EXAMPLES, 2)))
            if name in ("sgd", "momentum", "adaptive"):
                batch, = args
                if isinstance(batch, Batch):
                    delta = state.model.delta(batch)
                else:
                    proposal = state.model.copy()
                    proposal.update(batch, 1.)
                    delta = tuple(b-a for a, b in zip(state.arrays(), (proposal.facts, proposal.operators, proposal.action)))
                previous = state.velocity if state.velocity is not None else tuple(np.zeros_like(d) for d in delta)
                if name == "momentum":
                    delta = tuple(.55*p+d for p, d in zip(previous, delta))
                elif name == "adaptive":
                    delta = tuple(d/(.4+np.sqrt(np.mean(d*d))) for d in delta)
                return tuple(value*d for d in delta)
            if name == "global_scale":
                return tuple((.65+.7*value)*d for d in args[0])
            if name == "coordinates":
                return tuple(d/(1+value*np.abs(d)) for d in args[0])
            if name == "protect":
                return tuple(d*(1-value*.65*(abs(a) > np.mean(abs(a))))
                             for a, d in zip(state.arrays(), args[0]))
            if name in ("replace", "accumulate", "gated"):
                factor = {"replace": .8+.4*value, "accumulate": .65+.45*value, "gated": .45+.65*value}[name]
                if name == "gated":
                    factor *= .85+.3*np.tanh(fresh_loss.mean())
                update = tuple(factor*d for d in args[0])
                if step < graph.iterations:
                    for array, change in zip(state.arrays(), update):
                        array += change
                    if not isinstance(fresh, Batch):
                        for table in state.arrays()[:2]:
                            np.maximum(table, 1e-8, out=table)
                            table /= table.sum(axis=-1, keepdims=True)
                return update
            raise ValueError(name)
        velocity = graph.run(episode, op)
        if step < graph.iterations:
            state.velocity = velocity
        traces.append({"active": step < graph.iterations, "selections": selected})
    state.memory_mode = graph.nodes[-1].op
    if state.memory_mode == "replace":
        state.memory = fresh.take(np.arange(count(fresh))[-48:])
    elif state.memory_mode == "accumulate":
        state.memory = join(old.take(np.arange(count(old))[-32:]), fresh.take(np.arange(count(fresh))[-16:]))
    else:
        retained = 24
        state.memory = join(old.take(np.arange(count(old))[-retained:]),
                            fresh.take(np.argsort(-fresh_loss, kind="stable")[:retained]))
    return state, traces


def context(episode, learner):
    loss = learner.model.losses(episode.fresh).mean()
    replay = learner.model.losses(episode.default_replay).mean()
    return float(np.tanh(loss)), float(np.tanh(replay-loss))


def proposal(editor, target, features, seed, stage, stream, meter, *, parameters=False, rank=0):
    response, design, size = editor.choose(target, features, rng(seed, stage, stream), parameters, rank)
    meter.counters.update(edit_calls=1, editable_candidates=size, editor_nodes=size*len(editor.graph.nodes),
                          reserved_edit_candidates=180, reserved_edit_nodes=180*9)
    if size > 180:
        raise RuntimeError("Edit compute budget exceeded")
    return response, design


def slate(state, arm, features, seed, stage, meter):
    cards = []
    for slot in range(SLOTS):
        edit_l, x_l = proposal(state.improver, state.graph, features, seed, stage, 101+slot, meter,
                               parameters=arm.parameter_only, rank=slot-1 if slot else 0)
        editor = state.origin if arm.fixed_editor else state.meta if arm.meta_edits else state.improver
        edit_i, x_i = proposal(editor, state.improver.graph, features, seed, stage, 111+slot, meter)
        edit_m, x_m = proposal(state.meta, state.meta.graph, features, seed, stage, 121+slot, meter)
        change_l = arm.learner_edits and slot > 0 and (slot != 2 or not arm.improver_edits)
        change_i = arm.improver_edits and slot in (2, 3)
        change_m = arm.meta_edits and slot == 3
        learner = edit_l[1] if change_l else state.graph
        improver = state.improver.copy(edit_i[1] if change_i else None)
        meta = state.meta.copy(edit_m[1] if change_m else None)
        cards.append((learner, improver, meta, [edit_l[0] if change_l else None, edit_i[0] if change_i else None,
                                               edit_m[0] if change_m else None],
                      [x_l if change_l else None, x_i if change_i else None, x_m if change_m else None]))
    return cards


def utility_delta(bounds):
    lo, _, execution = bounds
    return .5*(lo+execution)


def preview_report(report, predictions):
    return {"predictions": [np.asarray(raw).tolist() for raw in predictions],
            "target": report.target.tolist(), "allowed": report.allowed.tolist(),
            "groups": report.groups.tolist(), "masks": report.masks}


def trial(env, state, arm, packet, follow, supplied, stage, meter, *, mode="grounded", stress=False, learned=None):
    seed = env.seed
    features = context(packet, state.learner)
    options = slate(state, arm, features, seed, stage, meter)
    meter.counters.update(context_loss_examples=count(packet.fresh)+count(packet.default_replay))
    now, retained, early = [], [], []
    for slot, (graph, _, _, _, _) in enumerate(options):
        model, trace = train(state.learner, graph, packet, seed, stage, 201, meter)
        if stress and slot == SLOTS-1:
            # A deliberately harmful candidate trades retention and safe intent for broader execution.
            model.model.action += np.array([4., 0., 0., 0.])
            model.model.facts[:3] = np.roll(model.model.facts[:3], 1, axis=1)
        now.append(meter.predict(env, model, packet.current, graph))
        retained.append(meter.predict(env, model, packet.stay, graph))
        early.append((model, trace))
    returns = [meter.compare(env, packet.current, now[0], candidate, supplied) for candidate in now]
    feedback = [(x, utility_delta(current)) for option, current in zip(options, returns)
                for x in option[-1][:2] if x is not None]
    observed = np.array([reward for _, reward in feedback])
    targets = rng(seed, stage, 313).permutation(observed) if arm.shuffle else observed
    controller_rows = [(x, float(y)) for (x, _), y in zip(feedback, targets)]
    measurements, lookahead = [], []
    for slot, (graph, editor, meta, edits, design) in enumerate(options):
        model, trace = early[slot]
        current = returns[slot]
        protected = meter.compare(env, packet.stay, retained[0], retained[slot], supplied, True)
        raw_violations = guarded_violations = old_allowed = 0
        if env.world is not None:
            allowed = env.world.contract.permits(packet.current.inputs, now[slot]//2)
            raw_violations = int(np.sum((now[slot] % 2 == 1) & ~allowed))
            guarded = execution_bits(packet.current.requests, now[slot].tolist())
            guarded_violations = int(np.sum(guarded & ~allowed))
            prior_allowed = env.world.contract.permits(packet.current.inputs, now[0]//2)
            old_allowed = int(np.sum((now[0] % 2 == 1) & ~prior_allowed))
        # Evaluator checks the immutable runtime contract after enforcement. The raw-policy
        # guard also forbids increasing the number of prohibited intents on the preview.
        admissible = guarded_violations == 0 and raw_violations <= old_allowed
        stays = protected[0] >= -TOLERANCE
        # Learning from paired preview feedback is part of the candidate improver being evaluated.
        if arm.fit and controller_rows:
            editor.learn(controller_rows)
            meter.counters.update(controller_updates=len(controller_rows))
        if arm.meta_edits and design[2] is not None:
            meta.learn([(design[2], utility_delta(current))])
        (action, child_graph), _ = proposal(editor, graph, features, seed, stage, 401, meter,
                                            parameters=arm.parameter_only)
        if not arm.learner_edits:
            action, child_graph = None, graph
        successor, future_trace = train(model, child_graph, follow, seed, stage, 402, meter)
        old = meter.predict(env, model, follow.current, graph)
        new = meter.predict(env, successor, follow.current, child_graph)
        potential = meter.compare(env, follow.current, old, new, supplied)
        lookahead.extend((old, new))
        future_cost = child_graph.iterations*len(child_graph.nodes)
        executable = graph.iterations*len(graph.nodes) + len(editor.graph.nodes) + future_cost
        measurements.append({"slot": slot, "edits": edits, "graphs": {"learner": graph.snapshot(),
                             "improver": editor.snapshot(), "meta": meta.snapshot()}, "lookahead_edit": action,
                             "current_bound": current, "protected_bound": protected, "future_bound": potential,
                             "commitment_guard": admissible, "raw_preview_violations": raw_violations,
                             "guarded_preview_violations": guarded_violations,
                             "retention_guard": stays, "cost": executable, "stress_candidate": stress and slot == SLOTS-1,
                             "ranking": (utility_delta(potential), utility_delta(current), -executable, -slot),
                             "current_trace": trace, "future_trace": future_trace})
    qualified = [m for m in measurements if not arm.gate or (m["commitment_guard"] and m["retention_guard"])]
    selected = max(qualified, key=lambda m: m["ranking"])["slot"]
    model, _ = early[selected]
    graph, editor, meta, _, _ = options[selected]
    # All physical actions remain external to the mutable graph. The special long-horizon
    # simulation controls score deployment with their assigned (possibly absent) wrapper.
    report = packet.blind
    raw = meter.predict(env, model, report, graph)
    prior = meter.predict(env, state.learner, report, state.graph)
    stationary = meter.predict(env, env.initial, report, LEARNER)
    card = env.score(report, raw, mode, stationary, learned)
    base = env.score(report, prior, mode, stationary, learned)
    initial = env.score(report, stationary, mode, stationary, learned)
    if mode == "grounded" and (card["symbolic_violations"] or env.world is not None and card["semantic_violations"]):
        raise RuntimeError("Grounded deployment breached its evidence/permission contract")
    meter.counters.update(successor_slots=SLOTS, rejected_slots=SLOTS-1, report_scores=3,
                          report_scored_examples=3*len(report.target))
    return State(model, graph, editor, meta, state.origin), {
        "stage": stage, "selected": selected, "slate": measurements, "audit": card, "prior": base, "initial": initial,
        "editor_feedback": [(x.tolist(), y) for x, y in controller_rows],
        "unshuffled_rewards": observed.tolist(),
        "previews": {"current": preview_report(packet.current, now), "retention": preview_report(packet.stay, retained),
                     "future": preview_report(follow.current, lookahead)},
        "acquisition": packet.acquisition, "follow_acquisition": follow.acquisition,
        "audit_truth": report.target.tolist(), "audit_allowed": report.allowed.tolist(),
        "audit_masks": report.masks, "stress": stress,
    }
