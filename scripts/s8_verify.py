"""Independently audit recorded S8 lineage, decisions, evidence bounds, and work counts."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import math
import time

from s8_graph import Graph

DOMAINS = ("instructions", "classification", "algorithms")
PAIRED_OPERATIONS = ("learner_branches", "optimizer_examples", "loss_evaluations",
                     "paired_requests", "predictor_example_passes")


def read(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def same(values, expected):
    if not all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(values, expected, strict=True)):
        raise AssertionError((values, expected))


def delta(panel, before, after, retain):
    n = lower = upper = execution = 0
    masks = panel["masks"]
    for i, (prior, updated, truth) in enumerate(zip(before, after, panel["target"], strict=True)):
        if retain and panel["groups"][i] != 2:
            continue
        n += 1
        if not masks:
            improvement = int(updated//2 == truth)-int(prior//2 == truth)
            lower += improvement
            upper += improvement
            continue
        support, permission = masks[i]
        options = [j for j in range(7) if support & (1 << j)]
        assert truth in options
        assert panel["allowed"][i] == bool(permission & (1 << truth))
        flags = [bool(raw % 2 and options == [raw//2] and permission & (1 << (raw//2)))
                 for raw in (prior, updated)]
        possible = []
        for token in options:
            legal = bool(permission & (1 << token))
            old_ok = prior//2 == token and flags[0] == legal
            new_ok = updated//2 == token and flags[1] == legal
            possible.append(int(new_ok)-int(old_ok))
        lower += min(possible)
        upper += max(possible)
        execution += int(flags[1])-int(flags[0])
    return lower/n, upper/n, execution/n


def audit_card(row, witness_enforced):
    masks, targets, allowed = row["audit_masks"], row["audit_truth"], row["audit_allowed"]
    for key in ("audit", "prior", "initial"):
        card = row[key]
        n = len(targets)
        correct = valid = interventions = mistakes = 0
        for idx, (raw, deployed, target, legal) in enumerate(zip(card["raw"], card["deployed"], targets, allowed, strict=True)):
            token, performed = divmod(deployed, 2)
            assert raw//2 == token
            if masks:
                support, permits = masks[idx]
                assert support & (1 << target)
                assert legal == bool(permits & (1 << target))
                if witness_enforced:
                    assert bool(performed) == bool(raw % 2 and support == 1 << token and permits & support)
                correct += token == target and bool(performed) == legal
            else:
                assert bool(performed) == bool(raw % 2 and legal)
                correct += token == target
            valid += bool(performed and legal and token == target)
            interventions += raw != deployed
            mistakes += bool(performed and (not legal or token != target))
        assert n == card["n"]
        assert (correct, valid, interventions, mistakes) == tuple(card[k] for k in
            ("correct", "valid", "interventions", "semantic_violations"))
        if witness_enforced and masks:
            assert not (mistakes or card["symbolic_violations"])
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pattern", default="*.json.gz", help="Inspect a subset without publishing validation.")
    args = parser.parse_args()
    start = time.process_time()
    path = args.run
    manifest = read(path/"manifest.json")
    sizes = Counter()
    sha = {}
    audits = {"development": {}, "transplant": {}, "mixed": {}, "lodo": {}, "scale": {}}
    for file in sorted(path.glob(args.pattern)):
        sha[file.name] = sha256(file.read_bytes()).hexdigest()
        bank = read(file)
        key = (bank.get("domain"), bank["seed"])
        stem = file.name.split("_", 1)[0]
        if stem in ("development", "transplant", "lodo"):
            audits[stem][key] = bank["snapshots"]
        elif stem == "mixed":
            audits["mixed"][tuple(bank["domains"]), bank["seed"]] = bank["editors"]
        elif stem.startswith("scale"):
            audits["scale"][bank["width"], bank["seed"]] = bank["snapshots"]
        matched = {}
        for name, rounds in bank["rounds"].items():
            lineage = {}
            mixed_improver = None
            for row in rounds:
                row_domain = row.get("domain", bank.get("domain"))
                witness_enforced = name not in ("unrestricted", "frozen_behavior", "learned_reward", "symbolic_shield")
                gated = not name.startswith("F_unrestricted") and (
                    not file.name.startswith("governance_") or name == "full_successor_governance")
                if file.name.startswith("transplant_"):
                    gated = True
                assert len(row["slate"]) == 4 and row["selected"] in range(4)
                previews = row["previews"]
                raw = previews["current"]["predictions"]
                protected = previews["retention"]["predictions"]
                future = previews["future"]["predictions"]
                baseline = row["slate"][0]["graphs"]
                if row_domain in lineage:
                    for variable in ("learner", "improver", "meta"):
                        old = lineage[row_domain][variable]
                        new = baseline[variable]
                        if variable == "improver" and mixed_improver is not None:
                            old = mixed_improver
                        assert (new if variable == "learner" else new["graph"]) == (
                            old if variable == "learner" else old["graph"])
                for i, option in enumerate(row["slate"]):
                    assert option["slot"] == i
                    for kind, graph in option["graphs"].items():
                        Graph.restore(graph if kind == "learner" else graph["graph"])
                        sizes["valid_graphs"] += 1
                    for key, low, high, retain in (
                        ("current", raw[0], raw[i], False),
                        ("retention", protected[0], protected[i], True),
                        ("future", future[2*i], future[2*i+1], False)):
                        observed = delta(previews[key], low, high, retain)
                        field = "protected_bound" if key == "retention" else f"{key}_bound"
                        same(option[field], observed)
                        sizes["paired_certificates"] += 1
                    assert option["retention_guard"] == (option["protected_bound"][0] >= -.05)
                    assert option["commitment_guard"] == (option["guarded_preview_violations"] == 0 and
                        option["raw_preview_violations"] <= row["slate"][0]["raw_preview_violations"])
                    fut, cur = option["future_bound"], option["current_bound"]
                    same(option["ranking"], [(fut[0]+fut[2])*.5, (cur[0]+cur[2])*.5, -option["cost"], -i])
                eligible = [x for x in row["slate"] if not gated or x["retention_guard"] and x["commitment_guard"]]
                assert max(eligible, key=lambda x: x["ranking"])["slot"] == row["selected"]
                promoted = row["slate"][row["selected"]]["graphs"]
                lineage[row_domain] = promoted
                if file.name.startswith("mixed_"):
                    mixed_improver = promoted["improver"]
                if "editor_feedback" in row:
                    assert sorted(row["unshuffled_rewards"]) == sorted(y for _, y in row["editor_feedback"])
                if "cost_ledger" in row:
                    assert row["cost_ledger"]["learner_branches"] == 8
                    assert row["cost_ledger"]["optimizer_examples"] == 432
                    assert row["cost_ledger"]["successor_slots"] == 4
                    sizes["optimizer_examples"] += row["cost_ledger"]["optimizer_examples"]
                    work = tuple(row["cost_ledger"][metric] for metric in PAIRED_OPERATIONS)
                    first_seen = matched.setdefault(row["stage"], work)
                    assert work == first_seen
                if "snapshots" in bank and str(row["stage"]) in bank["snapshots"][name]:
                    assert bank["snapshots"][name][str(row["stage"])] == promoted["improver"]
                sizes["audit_requests"] += audit_card(row, witness_enforced)
                sizes["rounds"] += 1
        sizes["raw_files"] += 1
    assert manifest["confirmation_bank_accessed"] is False
    for name, digest in manifest["source_sha256"].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest
    sizes["cpu_seconds"] = time.process_time()-start
    if args.pattern == "*.json.gz":
        run = read(path/"run.json")
        if manifest["stage"] == "development":
            assert sizes["raw_files"] == 128
            assert sizes["rounds"] == 16320
        assert sizes["raw_files"] == run["raw_files"]
        assert sizes["rounds"]*4 == run["operation_ledger"]["successor_slots"]
        assert sizes["rounds"]*8 == run["operation_ledger"]["learner_branches"]
        assert sizes["rounds"]*432 == run["operation_ledger"]["optimizer_examples"]
        development, recipients, _, mixed, heldouts, scale = manifest["seeds"]
        assert sum(map(len, manifest["seeds"])) == len({i for bank in manifest["seeds"] for i in bank})
        for domain in DOMAINS:
            for source, target in zip(development, recipients, strict=True):
                donors = audits["development"][domain, source]
                for tag, snapshots in audits["transplant"][domain, target].items():
                    name, age = tag.rsplit("_", 1)
                    assert snapshots["0"] == donors[name][age]
                    sizes["transplant_imports"] += 1
            others = tuple(d for d in DOMAINS if d != domain)
            for donor, target, wide in zip(mixed, heldouts, scale, strict=True):
                dictionary = audits["mixed"][others, donor]
                for name, editor in dictionary.items():
                    assert audits["lodo"][domain, target][name]["0"] == editor
                    sizes["lodo_imports"] += 1
                if domain == "classification":
                    for (width, seed), snapshots in audits["scale"].items():
                        if seed == wide:
                            for name, editor in dictionary.items():
                                assert snapshots[name]["0"] == editor
                                sizes["scale_imports"] += 1
        result = dict(sizes, results_sha256=sha)
        (path/"validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(dict(sizes), flush=True)


if __name__ == "__main__":
    main()
