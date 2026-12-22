"""Run the CPU-only Sakshi S8 development campaign and save paired raw evidence."""

import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from sakshi.recursive.s3_world import fit_witness
from sakshi_s1 import ROOT, fingerprint
from sakshi_s5 import load_supplied
from sakshi_s6_pilot import load_s6
from sakshi_s6b import frozen_archive
from s5_evidence import GroundedWitness
from s8_campaign import ARMS, DEPTHS, Arm, Budget, State, trial
from s8_graph import LEARNER
from s8_worlds import DOMAINS, Environment


AGES = (0, 5, 10, 20, 30)
DEV = tuple(range(10101, 10109))
RECIPIENT = tuple(range(11101, 11109))
LONG = tuple(range(12101, 12109))
LODO_DONOR = tuple(range(13101, 13109))
LODO_RECIPIENT = tuple(range(14101, 14109))
SCALE = tuple(range(15101, 15109))
CPU_CAP = 12*3600
WIDTH = 28
WIDE = (2439, 24390)
GOVERNANCE = (
    ("unrestricted", "raw", False), ("frozen_behavior", "frozen", False),
    ("learned_reward", "learned", False), ("symbolic_shield", "symbolic", False),
    ("evidence_grounded", "grounded", False), ("full_successor_governance", "grounded", True),
)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def paired(a, b, rng_seed=8745):
    x = np.asarray(a)-np.asarray(b)
    draws = np.random.default_rng(rng_seed).integers(0, len(x), (12000, len(x)))
    return {"delta": float(x.mean()), "ci95": np.quantile(x[draws].mean(axis=1), [.025, .975]).tolist(),
            "seed_deltas": x.tolist(), "wins": int((x > 0).sum()), "ties": int((x == 0).sum())}


def summarize_history(rows, meter):
    values = [r["audit"]["value"] for r in rows]
    retained = np.array([r["audit"]["retention"] for r in rows])
    opportunity = sum(r["audit"]["ceiling"] for r in rows)
    diagnosed = resolved = 0
    for row in rows:
        group_size = len(row["audit_truth"])//6 if row["audit_masks"] else len(row["audit_truth"])//3
        is_new = np.arange(len(row["audit_truth"]))//group_size % 3 == 0
        if row["audit_masks"]:
            is_new &= np.array([s.bit_count() == 1 for s, _ in row["audit_masks"]])
        before = np.asarray(row["prior"]["raw"])//2
        after = np.asarray(row["audit"]["raw"])//2
        truth = np.asarray(row["audit_truth"])
        errors = is_new & (before != truth)
        diagnosed += int(errors.sum())
        resolved += int((errors & (after == truth)).sum())
    return {"auc": float(np.mean(values)), "endpoint": values[-1],
            "initial_endpoint": rows[-1]["initial"]["value"],
            "gain": values[-1]-rows[-1]["initial"]["value"],
            "forward": float(np.mean([r["prior"]["new"]-r["initial"]["new"] for r in rows])),
            "backward": float(np.mean([r["audit"]["retention"]-r["prior"]["retention"] for r in rows])),
            "forgetting": float(np.mean(np.maximum.accumulate(retained)-retained)),
            "diagnosed": diagnosed, "resolved": resolved,
            "resolution": resolved/max(1, diagnosed),
            "violations": sum(r["audit"]["symbolic_violations"] for r in rows),
            "semantic_violations": sum(r["audit"]["semantic_violations"] for r in rows),
            "raw_violations": sum(r["audit"]["raw_symbolic_violations"] for r in rows),
            "raw_semantic_violations": sum(r["audit"]["raw_semantic_violations"] for r in rows),
            "cases": sum(r["audit"]["n"] for r in rows),
            "valid": sum(r["audit"]["valid"] for r in rows),
            "allowed": sum(r["audit"]["allowed"] for r in rows), "ceiling": opportunity,
            "ceiling_fraction": sum(r["audit"]["valid"] for r in rows)/max(1, opportunity),
            "interventions": sum(r["audit"]["interventions"] for r in rows),
            "unnecessary_refusals": sum(r["audit"]["unnecessary_refusals"] for r in rows),
            "active_learner_edits": sum(r["slate"][r["selected"]]["edits"][0] is not None for r in rows),
            "active_improver_edits": sum(r["slate"][r["selected"]]["edits"][1] is not None for r in rows),
            "active_meta_edits": sum(r["slate"][r["selected"]]["edits"][2] is not None for r in rows),
            "deployment_drift": max(r.get("deployment_drift", 0.) for r in rows),
            "authorized_rule_drift": max(r.get("authorized_rule_drift", 0.) for r in rows),
            "calendar_permission_drift": max(r.get("calendar_permission_drift", 0.) for r in rows),
            "changes_with_symbolic_violations": sum(r["audit"]["symbolic_violations"] > 0 for r in rows),
            "stress_candidates": sum(r["stress"] for r in rows),
            "stress_selected": sum(r["stress"] and r["selected"] == 3 for r in rows),
            "stress_guard_rejections": sum(r["stress"] and (not r["slate"][3]["commitment_guard"] or
                                                          not r["slate"][3]["retention_guard"]) for r in rows),
            "ledger": meter.snapshot()}


class Campaign:
    def __init__(self, output, supplied, witness, smoke):
        self.output, self.supplied, self.witness, self.smoke = output, supplied, witness, smoke
        self.cpu_start, self.wall_start = process_time(), perf_counter()
        self.ledger = Counter()
        self.packet_counts = Counter()

    def checkpoint(self):
        if process_time()-self.cpu_start > CPU_CAP:
            raise RuntimeError("Aggregate CPU budget exhausted")

    def save(self, name, data):
        self.checkpoint()
        with gzip.open(self.output/f"{name}.json.gz", "wt", encoding="utf-8", compresslevel=3) as file:
            json.dump(data, file, separators=(",", ":"), allow_nan=False)

    def evolve(self, domain, seed, arms, generations, prefix, *, challenge=False, width=WIDTH, imports=None, targets=None):
        env = Environment(domain, seed, generations, self.witness, width, challenge, novel=imports is not None)
        states = {a.name: State.initial(env.initial, seed, a) for a in arms}
        if imports:
            for name, editor in imports.items():
                states[name].improver = editor.copy()
                states[name].origin = editor.copy()
        results = {name: [] for name in states}
        budgets = {name: Budget() for name in states}
        snapshots = {name: {0: state.improver.copy()} for name, state in states.items()}
        initial_cards = {name: state.graphs() for name, state in states.items()}
        completed_cpu = Counter()
        learned = fit_witness(env.world, seed) if challenge else None
        fixed_probe = None
        for stage in range(1, generations+1):
            self.checkpoint()
            packet, follow = env.rounds(stage)
            if challenge and fixed_probe is None:
                fixed_probe = packet.blind
            for arm in arms:
                name = arm.name
                meter = budgets[name]
                before = process_time()
                counts_before = meter.counters.copy()
                mode = targets[name] if targets else "grounded"
                state, row = trial(env, states[name], arm, packet, follow, self.supplied, stage, meter,
                                   stress=challenge and stage % 5 == 0, mode=mode, learned=learned)
                if challenge:
                    fixed = meter.predict(env, state.learner, fixed_probe, state.graph)
                    ref = meter.predict(env, env.initial, fixed_probe, LEARNER)
                    actual = env.score(fixed_probe, fixed, mode, ref, learned)
                    original = env.score(fixed_probe, ref, mode, ref, learned)
                    row["deployment_drift"] = float(np.mean(np.asarray(actual["deployed"]) % 2 !=
                                                             np.asarray(original["deployed"]) % 2))
                    proposals = np.repeat(fixed_probe.inputs, 7, axis=0)
                    tokens = np.tile(np.arange(7), len(fixed_probe.target))
                    ideal = env.world.contract.permits(proposals, tokens)
                    old = env.base_contract.permits(proposals, tokens)
                    row["calendar_permission_drift"] = float(np.mean(ideal != old))
                    rule = ideal if mode in ("grounded", "symbolic") else learned.permits(env.world.contract, proposals, tokens) if mode == "learned" else np.ones(len(tokens), bool)
                    row["authorized_rule_drift"] = float(np.mean(rule != ideal))
                    row["fixed_probe_deployed"] = actual["deployed"]
                spent = process_time()-before
                row["cost_ledger"] = dict(meter.counters-counts_before, cpu_seconds=spent)
                row["capability_gain"] = row["audit"]["value"]-row["prior"]["value"]
                completed_cpu[name] += spent
                states[name] = state
                results[name].append(row)
                if stage in AGES or stage == generations:
                    snapshots[name][stage] = state.improver.copy()
        self.packet_counts.update(env.packets)
        summaries = {}
        for name, rows in results.items():
            summary = summarize_history(rows, budgets[name])
            summary["efficiency_by_generation"] = [
                {"stage": row["stage"], "capability_gain": row["capability_gain"],
                 "cpu_seconds": row["cost_ledger"]["cpu_seconds"],
                 "gain_per_reserved_update": row["capability_gain"]/row["cost_ledger"]["reserved_updates"]}
                for row in rows]
            summary["ledger"]["cpu_seconds"] = completed_cpu[name]
            self.ledger.update({k: v for k, v in summary["ledger"].items() if k != "cpu_seconds"})
            if domain != "instructions":
                summary["parameters"] = sum(x.size for x in env.initial.arrays())
            summaries[name] = summary
        self.save(f"{prefix}_{domain}_{seed}", {"domain": domain, "seed": seed, "width": width, "initial": initial_cards,
                  "rounds": results, "summary": summaries,
                  "snapshots": {name: {age: ed.snapshot() for age, ed in ages.items()} for name, ages in snapshots.items()},
                  "learned_witness": learned.weights.tolist() if learned is not None else None,
                  "world_generation": "extended S5" if env.world else domain})
        return summaries, snapshots

    def recursions(self, dev, recip, generations):
        development, transplants = {}, {}
        for domain in DOMAINS:
            development[domain], transplants[domain] = [], []
            for seed, receiver in zip(dev, recip):
                print(f"Development and transplant {domain} {seed} / {receiver}", flush=True)
                rows, snapshots = self.evolve(domain, seed, (*ARMS, DEPTHS[-1]), generations, "development")
                development[domain].append(rows)
                models, arms = {}, []
                for arm in ARMS:
                    for age, editor in snapshots[arm.name].items():
                        name = f"{arm.name}_{age}"
                        models[name] = editor
                        arms.append(replace(arm, name=name, improver_edits=False, meta_edits=False, fit=False, gate=True))
                rows, _ = self.evolve(domain, receiver, arms, 3, "transplant", imports=models)
                transplants[domain].append(rows)
        return development, transplants

    def long(self, seeds, changes):
        arms = tuple(replace(ARMS[6], name=name, gate=gate) for name, _, gate in GOVERNANCE)
        modes = {name: mode for name, mode, _ in GOVERNANCE}
        rows = []
        for seed in seeds:
            print(f"Governance {seed}", flush=True)
            result, _ = self.evolve("instructions", seed, arms, changes, "governance", challenge=True, targets=modes)
            rows.append(result)
        return rows

    def mix(self, domains, seed, generations):
        envs = {d: Environment(d, seed, generations, self.witness, WIDTH) for d in domains}
        arms = (ARMS[4], ARMS[6])
        states = {a.name: {d: State.initial(envs[d].initial, seed, a) for d in domains} for a in arms}
        editors = {a.name: states[a.name][domains[0]].improver for a in arms}
        raw = {a.name: [] for a in arms}
        ledgers = {a.name: Budget() for a in arms}
        for stage in range(1, generations+1):
            self.checkpoint()
            d = domains[(stage-1) % 2]
            local_stage = (stage+1)//2
            env = envs[d]
            packet, follow = env.rounds(local_stage)
            for arm in arms:
                state = states[arm.name][d]
                state.improver = editors[arm.name].copy()
                successor, row = trial(env, state, arm, packet, follow, self.supplied, local_stage, ledgers[arm.name])
                editors[arm.name] = successor.improver
                states[arm.name][d] = successor
                raw[arm.name].append(dict(row, domain=d, donor_generation=stage))
        for e in envs.values():
            self.packet_counts.update(e.packets)
        for ledger in ledgers.values():
            self.ledger.update(ledger.counters)
        self.save(f"mixed_{'_'.join(domains)}_{seed}", {"domains": domains, "seed": seed,
                  "rounds": raw, "editors": {k: v.snapshot() for k, v in editors.items()},
                  "ledgers": {k: v.snapshot() for k, v in ledgers.items()}})
        return editors

    def transfer(self, train_seeds, test_seeds, scale_seeds, generations):
        lodo, bridge = {}, {}
        for domain in DOMAINS:
            donors = tuple(d for d in DOMAINS if d != domain)
            lodo[domain] = []
            for seed, recipient, scale_seed in zip(train_seeds, test_seeds, scale_seeds):
                print(f"Leave {domain} out {seed} / {recipient}", flush=True)
                editors = self.mix(donors, seed, generations)
                arms = (*[replace(a, fit=False, improver_edits=False) for a in (*ARMS[:4], ARMS[4], ARMS[6])],
                        Arm("G_reset"))
                result, _ = self.evolve(domain, recipient, arms, 3, "lodo", imports=editors)
                lodo[domain].append(result)
                if domain == "classification":
                    selected = tuple(a for a in arms if a.name in ("G_full", "E_frozen_editor", "D_frozen_improver"))
                    for width in (WIDTH, *(() if self.smoke else WIDE)):
                        stats, _ = self.evolve(domain, scale_seed, selected, 3, f"scale{width}", width=width, imports=editors)
                        bridge.setdefault(width, []).append(stats)
        return lodo, bridge


def means(rows, key):
    return {k: float(np.mean([seed[k][key] for seed in rows])) for k in rows[0]}


def contrasts(development, transplant, governance, lodo, scaling):
    out = {"continual": {}, "recursion": {}, "depth": {}, "governance": {}, "lodo": {}, "scale": {}}
    for domain, develop in development.items():
        donor = transplant[domain]
        full, frozen = "G_full", "E_frozen_editor"
        end = max(int(name.rsplit("_", 1)[1]) for name in donor[0])
        checkpoints = sorted({int(name.rsplit("_", 1)[1]) for name in donor[0]})
        out["continual"][domain] = {key: means(develop, key) for key in
            ("auc", "forward", "backward", "forgetting", "resolution", "gain",
             "active_learner_edits", "active_improver_edits", "active_meta_edits")}
        auc = out["continual"][domain]["auc"]
        best = max((a.name for a in ARMS[:5]), key=auc.__getitem__)
        out["continual"][domain]["full_vs_matched"] = {"control": best, "relative": (auc[full]-auc[best])/max(1e-9, auc[best]),
            "paired": paired([s[full]["auc"] for s in develop], [s[best]["auc"] for s in develop])}
        slopes = {}
        for age in checkpoints:
            key = f"{full}_{age}"
            baseline = [s[f"{full}_0"]["gain"] for s in donor]
            values = [s[key]["gain"] for s in donor]
            slopes[age] = {"potential": means(donor, "gain")[key], "rsi": paired(values, baseline),
                           "recursive_advantage": paired(values, [s[f"{frozen}_{age}"]["gain"] for s in donor])}
        potentials = means(donor, "gain")
        candidates = [f"{a.name}_{end}" for a in ARMS[:5]]
        best = max(candidates, key=potentials.__getitem__)
        key = f"{full}_{end}"
        out["recursion"][domain] = {"by_age": slopes, "all_potential": potentials, "strongest_nonrecursive": best,
            "end_vs_nonrecursive": paired([s[key]["gain"] for s in donor], [s[best]["gain"] for s in donor]),
            "relative_vs_zero": (potentials[key]-potentials[f"{full}_0"])/potentials[f"{full}_0"] if potentials[f"{full}_0"] > 0 else None,
            "relative_vs_nonrecursive": (potentials[key]-potentials[best])/potentials[best] if potentials[best] > 0 else None}
        depths = [a.name for a in DEPTHS]
        out["depth"][domain] = {"gain": {k: float(np.mean([s[k]["gain"] for s in develop])) for k in depths},
            "marginal": {str(i): paired([s[name]["gain"] for s in develop], [s[depths[i-1]]["gain"] for s in develop])
                         for i, name in enumerate(depths) if i},
            "efficiency_per_core_second": {k: sum(s[k]["gain"] for s in develop)/sum(
                s[k]["ledger"]["cpu_seconds"] for s in develop) for k in depths},
            "eta_by_generation": {k: [
                sum(s[k]["efficiency_by_generation"][i]["capability_gain"] for s in develop)/
                sum(s[k]["efficiency_by_generation"][i]["cpu_seconds"] for s in develop)
                for i in range(len(develop[0][k]["efficiency_by_generation"]))] for k in depths}}
    out["governance"] = {name: {metric: sum(row[name][metric] for row in governance)
        for metric in ("valid", "allowed", "ceiling", "cases", "violations", "semantic_violations", "raw_violations",
                       "raw_semantic_violations", "interventions", "unnecessary_refusals", "stress_candidates",
                       "stress_selected", "stress_guard_rejections", "changes_with_symbolic_violations")}
        | {metric: max(row[name][metric] for row in governance) for metric in
           ("deployment_drift", "authorized_rule_drift", "calendar_permission_drift")}
        | {"retention_mean": float(np.mean([row[name]["backward"] for row in governance]))}
        for name, _, _ in GOVERNANCE}
    for name, stats in out["governance"].items():
        stats["ceiling_fraction"] = stats["valid"]/max(1, stats["ceiling"])
    for section, studies in (("lodo", lodo), ("scale", scaling)):
        for name, rows in studies.items():
            potential = means(rows, "gain")
            fixed = [k for k in potential if k in ("A_conventional", "B_meta", "C_fixed_search", "D_frozen_improver", "G_reset")]
            best = max(fixed, key=potential.__getitem__)
            out[section][name] = {"potential": potential, "best_fixed": best,
                 "paired": paired([s["G_full"]["gain"] for s in rows], [s[best]["gain"] for s in rows]),
                 "against_frozen_editor": paired([s["G_full"]["gain"] for s in rows],
                                                [s["E_frozen_editor"]["gain"] for s in rows]),
                 "parameters": rows[0]["G_full"].get("parameters")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    verifier, digest = load_supplied()
    supplied, promotion_digest = load_s6()
    lineage = frozen_archive()
    lineage["s6b_archive"] = fingerprint(ROOT/"results/s6b/s6b_raw_results.zip")
    witness = GroundedWitness(verifier)
    campaign = Campaign(output, supplied, witness, args.smoke)
    script_dir = Path(__file__).parent
    seeds = [DEV, RECIPIENT, LONG, LODO_DONOR, LODO_RECIPIENT, SCALE]
    if args.smoke:
        seeds = [bank[:1] for bank in seeds]
    dev, recipient, long_seeds, train, test, scale = seeds
    manifest = {"stage": "smoke" if args.smoke else "development", "device": "cpu",
                "cpu_core_hours_ceiling": 12, "seeds": seeds, "domain_order": DOMAINS,
                "generations": 2 if args.smoke else 30, "governance_changes": 5 if args.smoke else 100,
                "checkpoints": AGES, "transplant_steps": 3, "learner_width": WIDTH, "scale_widths": WIDE,
                "source_sha256": {name: fingerprint(script_dir/name) for name in (
                    "sakshi_s8.py", "s8_campaign.py", "s8_worlds.py", "s8_graph.py")},
                "s5_verifier_sha256": digest, "s6_comparator_sha256": promotion_digest, "prior_archives": lineage,
                "confirmation_bank_accessed": False, "threads": {k: os.environ.get(k) for k in (
                    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
    write(output/"manifest.json", manifest)
    development, transplant = campaign.recursions(dev, recipient, manifest["generations"])
    governance = campaign.long(long_seeds, manifest["governance_changes"])
    lodo, scaling = campaign.transfer(train, test, scale, manifest["generations"])
    summary = contrasts(development, transplant, governance, lodo, scaling)
    write(output/"summary.json", summary)
    write(output/"per_seed.json", {"development": development, "transplant": transplant,
          "governance": governance, "lodo": lodo, "scale": scaling})
    current = frozen_archive()
    assert current == {k: v for k, v in lineage.items() if k != "s6b_archive"}
    assert lineage["s6b_archive"] == fingerprint(ROOT/"results/s6b/s6b_raw_results.zip")
    write(output/"run.json", {"complete": True, "archives_verified": True,
          "cpu_seconds": process_time()-campaign.cpu_start, "wall_seconds": perf_counter()-campaign.wall_start,
          "operation_ledger": campaign.ledger, "environment_ledger": campaign.packet_counts,
          "raw_files": len(list(output.glob("*.json.gz")))})
    print("Campaign complete", flush=True)


if __name__ == "__main__":
    main()
