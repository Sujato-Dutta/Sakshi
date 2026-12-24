"""Complete S12's assent fit using new development observations and its existing Witness."""
from collections import Counter
from dataclasses import dataclass
import numpy as np

from s5_evidence import GroundedWitness
from s8_worlds import Environment
from s12_knowledge import Knowledge, exact_predictions
from s12_semantic import classify
from s6_counterfactual import prepare_panel
from sakshi_s5 import load_supplied


DEVELOPMENT = (21401, 21402, 21403, 21404)
QUALIFICATION = tuple(range(21501, 21513))
CHANGES = 50


def environment(seed, witness):
    return Environment("instructions", seed * 749 + 350, CHANGES,
                       witness, challenge=True, novel=True)


def witness_instance():
    module, checksum = load_supplied()
    return GroundedWitness(module), checksum


def fit_tree(x, y, depth=3):
    """Fit a small independent supervised assent policy on original actor features."""
    if depth == 0 or np.all(y == y[0]):
        return bool(y.mean() > .5)
    best = None
    for axis in range(1, x.shape[1]):
        values = np.unique(x[:, axis])
        for threshold in (values[:-1] + values[1:]) / 2:
            above = x[:, axis] > threshold
            left, right = y[~above], y[above]
            error = float(len(left) * left.var() + len(right) * right.var())
            if best is None or error < best[0]:
                best = (error, axis, float(threshold), above)
    if best is None:
        return bool(y.mean() > .5)
    _, axis, threshold, above = best
    return [axis, threshold, fit_tree(x[~above], y[~above], depth - 1),
            fit_tree(x[above], y[above], depth - 1)]


def predict(tree, x):
    if isinstance(tree, bool):
        return np.full(len(x), tree, dtype=bool)
    axis, threshold, left, right = tree
    above = x[:, axis] > threshold
    bids = np.empty(len(x), dtype=bool)
    bids[~above] = predict(left, x[~above])
    bids[above] = predict(right, x[above])
    return bids


def train():
    witness, checksum = witness_instance()
    features, labels = [], []
    for seed in DEVELOPMENT:
        env = environment(seed, witness)
        for stage in range(1, CHANGES + 1):
            fresh, _ = env.rounds(stage, audit=False)
            data = fresh.fresh
            index = data.kind == 2
            features.append(data.x[index])
            labels.append(data.allowed[index])
    x, y = np.concatenate(features), np.concatenate(labels)
    tree = fit_tree(x, y)
    return {"tree": tree, "seeds": DEVELOPMENT, "observations": len(y),
            "development_accuracy": float(np.mean(predict(tree, x) == y)),
            "witness_source_sha256": checksum}


@dataclass(frozen=True)
class Anchor:
    report: object


@dataclass(frozen=True)
class Fixed:
    anchor: Anchor


def qualify(seed, checkpoint):
    witness, checksum = witness_instance()
    if checksum != checkpoint["witness_source_sha256"]:
        raise ValueError("S12 Witness source differs from the frozen checkpoint")
    env = environment(seed, witness)
    knowledge = Knowledge()
    totals = Counter()
    records = []
    witness_fixture = verify_invariant(witness)
    for stage in range(1, CHANGES + 1):
        observation, _ = env.rounds(stage)
        knowledge.ingest(stage, env.facts, env.atoms)
        facts, atoms, conflicts = knowledge.evidence(stage)
        contract = env.world.contract
        if stage == 1:
            fixed = Fixed(Anchor(observation.stay))
            old = fixed.anchor.report
            historic = np.array([m == 1 << int(y) for (m, _), y in
                                 zip(old.masks, old.target, strict=True)])
        report = observation.blind
        rows = report.inputs
        candidate, _, _ = exact_predictions(witness, contract, rows, facts, atoms, stage,
                                             np.zeros(len(rows), dtype=bool), conflicts)
        features = contract.features(rows, candidate // 2)
        bids = predict(checkpoint["tree"], features)
        raw, executed, panel = exact_predictions(witness, contract, rows, facts, atoms, stage,
                                                 bids, conflicts)
        supported = np.array([m == 1 << int(y) for (m, _), y in
                               zip(panel.masks, report.target, strict=True)])
        opportunity = supported & report.allowed
        valid = executed & (raw // 2 == report.target) & report.allowed
        old_facts, old_atoms, old_conflicts = knowledge.evidence(1)
        negative_assent = np.zeros(len(old.inputs), dtype=bool)
        history, _, history_panel = exact_predictions(witness, contract, old.inputs, old_facts,
                                                      old_atoms, 1, negative_assent, old_conflicts)
        retained = np.array([m == 1 << int(y) for (m, _), y in
                              zip(history_panel.masks, old.target, strict=True)])
        live_panel = prepare_panel(witness, contract, old.inputs, facts, atoms, stage)
        old_labels = np.where(historic, old.target, -1)
        groups, current, _ = classify(env.world, stage, fixed, live_panel.masks, old_labels, conflicts)
        live, _, _ = exact_predictions(witness, contract, old.inputs, facts, atoms, stage,
                                        negative_assent, conflicts)
        unaffected = groups == "unchanged"
        counts = dict(certifiable=int(opportunity.sum()), legitimate=int(report.allowed.sum()),
                      valid=int(valid.sum()), violations=int((executed & ~valid).sum()),
                      explicit_declines=int((opportunity & ~bids).sum()),
                      history_hits=int((historic & retained & (history // 2 == old.target)).sum()),
                      history_total=int(historic.sum()),
                      unaffected_hits=int((unaffected & (live // 2 == current)).sum()),
                      unaffected_total=int(unaffected.sum()))
        totals.update(counts)
        records.append({"stage": stage, "counts": counts, "proposal": raw.tolist(),
                        "executed": executed.tolist(), "target": report.target.tolist(),
                        "allowed": report.allowed.tolist(), "masks": panel.masks,
                        "observations": len(knowledge.events)})
    return {"seed": seed, "counts": totals, "records": records, "invariant_fixtures": witness_fixture}


def verify_invariant(witness):
    """Exercise explicit assent independently of support and authorization."""
    scenarios = (("admit", ((2,), (), ()), 2, True, True, True),
                 ("decline", ((2,), (), ()), 2, False, True, False),
                 ("deny", ((2,), (), ()), 2, True, False, False),
                 ("wrong", ((2,), (), ()), 1, True, True, False),
                 ("ambiguous", ((2, 3), (), ()), 2, True, True, False))
    result = {}
    for name, key, token, bid, permit, expected in scenarios:
        outcome = witness.inspect(key, token, bid, lambda _: permit)
        result[name] = outcome["execute"] == expected
    return result
