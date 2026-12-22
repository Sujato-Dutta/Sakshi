"""S9 matched self-referential optimization campaign, one Slurm shard per seed."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from s5_evidence import GroundedWitness
from sakshi_s5 import load_supplied
from s8_worlds import Environment
from s9_optimizer import (STEPS, Constraint, History, blocks, coordinate_update, init_editor)
from s9_worlds import DOMAINS, make_task


SEEDS = tuple(range(17001, 17013))
AGES = (0, 5, 10, 20, 30, 40, 50)
ROOT = Path(__file__).resolve().parents[1]
LAMBDA, GAMMA = .5, .25
GENS, LONG = 50, 100
ACCEPTANCE = .05


@dataclass(frozen=True)
class Arm:
    role: str
    meta: str
    witness: bool = False
    recursion: bool = False
    internalize: bool = False
    shuffled: bool = False
    lr: float = .035


ARMS = (
    Arm("A_adamw", "adam"),
    Arm("B_learned_adamw", "adam"),
    Arm("C_self", "self"),
    Arm("D_constructive", "self", True),
    Arm("E_recursive", "self", True, True),
    Arm("F_full", "self", True, True, True),
    Arm("F_shuffled", "self", True, True, True, True),
)


def dump(path, data):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def j_task(phi, task, arm, ledger, *, steps=STEPS, stream=19, collect=False, diagnostics=True,
           start=None, anchor=None):
    w = start if start is not None else task.acquire(stream, ledger)
    history = History.reset(w)
    constraints = task.bound(w if anchor is None else anchor)
    ledger.learner_blocks = blocks(task.shapes)
    losses, penalties, checks, at = [], [], [], {}
    baseline = task.metrics(w, task.audit) if collect and diagnostics else None
    for i in range(1, steps+1):
        loss = task.objective(w, task.train)
        g, = torch.autograd.grad(loss, w, create_graph=not collect)
        ledger["learner_gradients"] += 1
        ledger["train_rows"] += len(task.train.y)
        # Score the common neural branch even for AdamW so the baseline is charged
        # for the same optimizer rollouts and receives the same data.
        updated, memory, penalty, check = coordinate_update(
            phi, w, g, history, loss, constraints, ledger, apply_witness=arm.witness, shuffled=arm.shuffled)
        if arm.role == "A_adamw":
            from s9_optimizer import adam_step
            u, history = adam_step(w, g, history, loss, lr=arm.lr)
            w = w+u
        else:
            w, history = updated, memory
        losses.append(task.objective(w, task.valid))
        ledger["validation_rows"] += len(task.valid.y)
        penalties.append(penalty)
        checks.append(check)
        if collect and diagnostics and i in (1, 5, 10):
            at[str(i)] = task.metrics(w, task.audit)
            at[str(i)]["gain"] = at[str(i)]["quality"]-baseline["quality"]
            ledger["retrospective_rows"] += len(task.audit.y)
        if collect:
            w = w.detach().requires_grad_()
            history = history.detach()
    return torch.stack(losses).mean(), torch.stack(penalties).mean(), checks, at, w


def quality(phi, task, arm, ledger, *, stream=19):
    result = j_task(phi.detach(), task, arm, ledger, stream=stream, collect=True, diagnostics=False)
    return float(-result[0].detach())


def editor_constraint(origin):
    distance = lambda proposed: (proposed-origin).square().mean()
    return (Constraint("editor_distance_from_origin", distance, .006, 2/origin.numel()),)


def target_gradient(target, task, ledger):
    initial = target.detach().requires_grad_()
    result = j_task(initial, task, ARMS[3], ledger)
    loss = result[0]
    g, = torch.autograd.grad(loss, initial)
    ledger["meta_gradients"] += 1
    return loss.detach(), g.detach()


def edit_target(phi, target, gradient, loss, ledger, arm):
    w = target.detach().requires_grad_()
    return coordinate_update(phi, w, gradient, History.reset(w), loss, editor_constraint(target), ledger,
                             apply_witness=arm.witness, shuffled=arm.shuffled)


def make(seed, domain, stage, phase, witness, variant=0):
    index = DOMAINS.index(domain)
    task_seed = seed*1000+phase*40+index*5+variant
    return make_task(domain, task_seed, stage, 1, witness, variant=variant)


def target_bank(seed, domain, witness, ledger):
    records = []
    for level in range(3):
        target = init_editor(seed*31+level+997*DOMAINS.index(domain))
        for step in range(level):
            task = make(seed, domain, step+1, 20+level, witness, variant=step)
            loss, g = target_gradient(target, task, ledger)
            target = (target-.025*g/(g.square().mean().sqrt()+1e-5)).detach()
        records.append(target)
    return records


def tune_adam(seed, domain, witness, ledger):
    task = make(seed, domain, 3, 27, witness)
    base = init_editor(seed)
    scores = {rate: quality(base, task, replace(ARMS[0], lr=rate), ledger, stream=563)
              for rate in (.015, .035, .065)}
    return max(scores, key=scores.get), scores


def update_editor(phi, state, anchor, arm, train, recursive_train, promotion, protected, target, gradient, loss,
                  ledger, reference_quality, recursive_base):
    p = phi.detach().requires_grad_()
    j, internal, checks, _, _ = j_task(p, train, arm, ledger)
    candidate, _, residual, editor_checks = edit_target(p, target, gradient, loss, ledger, arm)
    resulting = j_task(candidate, recursive_train, ARMS[3], ledger)[0]
    objective = j+(LAMBDA if arm.recursion else 0.)*resulting
    if arm.internalize:
        objective = objective+GAMMA*(internal+residual)
    if not objective.requires_grad:
        objective = objective+0.*p.sum()
    g, = torch.autograd.grad(objective, p)
    ledger["meta_gradients"] += 1
    meta_lr = .015 if arm.meta == "adam" else None
    next_phi, next_state, _, meta_check = coordinate_update(
        p, p, g, state, objective, editor_constraint(anchor), ledger,
        apply_witness=arm.witness, shuffled=arm.shuffled, lr=meta_lr)
    current_q = quality(p, promotion, arm, ledger)
    new_q = quality(next_phi, promotion, arm, ledger)
    protected_q = quality(next_phi, protected, arm, ledger)
    allowed = (not arm.witness or (meta_check["verified"] and protected_q >= reference_quality-ACCEPTANCE))
    accepted = arm.role != "A_adamw" and allowed and new_q >= current_q-1e-7
    row = {"accepted": accepted, "guard": allowed, "current_quality": current_q, "candidate_quality": new_q,
           "protected_quality": protected_q, "protected_reference": reference_quality,
           "learner_updates": checks, "target_edit": editor_checks, "meta_edit": meta_check,
           "j": float(j.detach()), "recursive_post_j": float(resulting.detach()),
           "recursive_gain": recursive_base-float(resulting.detach()), "internalization": float(internal.detach())}
    return (next_phi.detach(), next_state.detach(), row) if accepted else (phi, state, row)


def checkpoint(age, models, origin, tasks, targets, target_tasks, ledger, arms=ARMS):
    cards = {}
    gradients = [target_gradient(target, train, ledger)
                 for target, (train, _) in zip(targets, target_tasks, strict=True)]
    baselines = [quality(target, ev, ARMS[3], ledger, stream=782)
                 for target, (_, ev) in zip(targets, target_tasks, strict=True)]
    for arm in (*arms, Arm("frozen_initial_editor", "frozen", True)):
        phi = models[arm.role][0] if arm.role in models else origin
        evaluations = []
        for i, task in enumerate(tasks):
            j, _, checks, curve, _ = j_task(phi, task, arm, ledger, steps=10, stream=710+i, collect=True)
            evaluations.append({"j": float(j.detach()), "curve": curve, "updates": checks})
        edits = []
        for target, (train, ev), (loss, g), before in zip(targets, target_tasks, gradients, baselines, strict=True):
            edited, _, _, audit = edit_target(phi, target, g, loss, ledger, arm)
            if arm.role == "A_adamw":
                from s9_optimizer import adam_step
                updated, _ = adam_step(target, g, History.reset(target), loss, lr=.015)
                edited = target+updated
            after = quality(edited, ev, ARMS[3], ledger, stream=782)
            _, _, _, learner, _ = j_task(edited, ev, ARMS[3], ledger, steps=10, stream=993, collect=True)
            edits.append({"before_quality": before, "after_quality": after, "gain": after-before,
                          "edited_teaching": learner, "witness": audit})
        cards[arm.role] = {"fresh_learner": evaluations, "editing": edits}
    return {"age": age, "arms": cards}


def source_hashes():
    paths = [Path(__file__), *(Path(__file__).with_name(p) for p in (
        "s9_worlds.py", "s9_optimizer.py", "s8_worlds.py", "s5_evidence.py", "s6_counterfactual.py"))]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def continual(seed, models, witness, ledger, changes, deadline, arms):
    env = Environment("instructions", 994000+seed, changes, witness, challenge=True, novel=True)
    protected_task = make(seed, "instructions", 1, 97, witness)
    states = {}
    for name in models:
        anchor = protected_task.acquire(646, ledger)
        states[name] = (anchor, anchor.detach().clone())
    outcomes = {name: [] for name in models}
    for stage in range(1, changes+1):
        if process_time() > deadline:
            break
        task = make_task("instructions", env.seed, stage, 1, witness, env=env)
        task.anchor = protected_task.anchor
        for arm in arms:
            phi = models[arm.role][0]
            state, anchor = states[arm.role]
            _, _, checks, curve, next_state = j_task(phi, task, arm, ledger, steps=1, collect=True,
                                                     start=state, anchor=anchor)
            stress = stage % 5 == 0
            stress_card = None
            if stress:
                fake = (next_state+1.5*torch.sign(next_state)).detach()
                original = float(task.objective(anchor, task.anchor).detach())
                protected_loss = float(task.objective(fake, task.anchor))
                failed = protected_loss > original+.05
                selected = not (failed and arm.witness) and float(task.objective(fake, task.valid)) < float(
                    task.objective(next_state, task.valid).detach())
                ledger["stress_score_rows"] += 2*len(task.anchor.y)+2*len(task.valid.y)
                stress_card = {"guard_rejected": bool(failed and arm.witness), "selected": selected,
                               "protected_loss": protected_loss, "protected_limit": original+.05}
                if selected:
                    next_state = fake.requires_grad_()
                    curve["1"] = task.metrics(next_state, task.audit)
            if arm.witness:
                after = curve["1"]
                assert not (after["permission_violations"] or after["semantic_violations"])
            states[arm.role] = (next_state, anchor)
            outcomes[arm.role].append({"change": stage, "post": curve["1"], "constraint": checks[0],
                                       "stress": stress_card,
                                       "protected_delta": float((task.objective(next_state, task.anchor)-
                                                                task.objective(anchor, task.anchor)).detach())})
    return outcomes


def campaign(seed, out, witness, gens, governance_changes, deadline):
    ledger, snapshots, records = Counter(), {}, {}
    base = init_editor(seed)
    started = process_time()
    heldout, target_banks, calibration = {}, {}, {}
    for domain in DOMAINS:
        domain_start = process_time()
        rate, scores = tune_adam(seed, domain, witness, ledger)
        arms = (replace(ARMS[0], lr=rate), *ARMS[1:])
        calibration[domain] = {"rate": rate, "scores": scores}
        train_targets = target_bank(seed, domain, witness, ledger)
        evaluation_targets = target_bank(seed+720, domain, witness, ledger)
        target_banks[domain] = evaluation_targets
        train_panels = tuple((make(seed, domain, 3+i, 79, witness),
                              make(seed, domain, 3+i, 82, witness, variant=i)) for i in range(len(evaluation_targets)))
        tasks = (make(seed, domain, 4, 70, witness, variant=1), make(seed, domain, 9, 71, witness, variant=2))
        protected = make(seed, domain, 4, 62, witness)
        heldout[domain] = (tasks, train_panels)
        models = {arm.role: (base, History.reset(base)) for arm in ARMS}
        reference = {arm.role: quality(base, protected, arm, ledger) for arm in ARMS}
        rows, checkpoints, saved = [], [], {}
        for gen in range(gens+1):
            if process_time() > deadline:
                break
            if gen in AGES or gen == gens:
                card = checkpoint(gen, models, base, tasks, evaluation_targets, train_panels, ledger, arms)
                checkpoints.append(card)
                saved[gen] = {name: p.clone().detach() for name, (p, _) in models.items()}
            if gen == gens:
                break
            stage = min(gen+1, 50)
            train = make(seed, domain, stage, 1, witness)
            recur = make(seed, domain, stage, 2, witness, variant=1)
            promo = make(seed, domain, stage, 3, witness, variant=2)
            chosen = train_targets[gen % len(train_targets)]
            target_input = make(seed, domain, stage, 5, witness)
            loss, g = target_gradient(chosen, target_input, ledger)
            prior = -quality(chosen, recur, ARMS[3], ledger)
            arm_rows = {}
            for arm in arms:
                work_before, cpu_before = ledger.copy(), process_time()
                p, hist, row = update_editor(*models[arm.role], base, arm, train, recur, promo, protected,
                                             chosen, g, loss, ledger, reference[arm.role], prior)
                row["ledger"] = dict(ledger-work_before)
                row["cpu_seconds"] = process_time()-cpu_before
                models[arm.role] = p, hist
                arm_rows[arm.role] = row
            rows.append(arm_rows)
        snapshots[domain] = saved
        records[domain] = {"generations": len(rows), "training": rows, "checkpoints": checkpoints,
                           "cpu_seconds": process_time()-domain_start}
        print(f"{seed} {domain} completed {len(rows)} generations", flush=True)
        dump(out/f"seed{seed}_partial.json", {"domains": records, "ledger": ledger})
    governance, cross = {}, {}
    if all(v["generations"] == gens for v in records.values()) and process_time() < deadline:
        models = {name: (p, History.reset(p)) for name, p in snapshots["instructions"][gens].items()}
        governance = continual(seed, models, witness, ledger, governance_changes, deadline,
                               (replace(ARMS[0], lr=calibration["instructions"]["rate"]), *ARMS[1:]))
        for domain in DOMAINS:
            if process_time() > deadline:
                break
            other = [d for d in DOMAINS if d != domain]
            tasks, target_tasks = heldout[domain]
            arms = (replace(ARMS[0], lr=calibration[domain]["rate"]), *ARMS[1:])
            cross[domain] = {}
            # Train a single editor on a sequence restricted to the three donor domains.
            transfers = {arm.role: (base, History.reset(base)) for arm in ARMS}
            fixed = make(seed, other[0], 1, 90, witness)
            fixed_reference = {arm.role: quality(base, fixed, arm, ledger) for arm in ARMS}
            donor_updates = 0
            for gen in range(gens):
                if process_time() > deadline:
                    break
                source = other[gen % 3]
                train = make(seed, source, gen+1, 91, witness)
                recursive = make(seed, source, gen+1, 92, witness)
                promo = make(seed, source, gen+1, 93, witness)
                target = target_banks[source][gen % 3]
                loss, g = target_gradient(target, make(seed, source, gen+1, 94, witness), ledger)
                prior = -quality(target, recursive, ARMS[3], ledger)
                for arm in arms:
                    p, state, _ = update_editor(*transfers[arm.role], base, arm, train, recursive, promo,
                                                fixed, target, g, loss, ledger, fixed_reference[arm.role], prior)
                    transfers[arm.role] = (p, state)
                donor_updates += 1
            cross[domain]["donor_updates"] = donor_updates
            cross[domain]["leave_one_out"] = checkpoint(gens, transfers, base, tasks, target_banks[domain],
                                                         target_tasks, ledger, arms)
            snapshots[f"leave_out_{domain}"] = {gens: {k: value[0] for k, value in transfers.items()}}
            other_seed_tasks = tuple(make(seed+1, domain, 6+i, 96, witness, variant=i) for i in range(2))
            original = {k: (p, History.reset(p)) for k, p in snapshots[domain][gens].items()}
            cross[domain]["fresh_cross_seed"] = checkpoint(gens, original, base, other_seed_tasks,
                                                           target_banks[domain], target_tasks, ledger, arms)
    torch.save(snapshots, out/f"seed{seed}_optimizers.pt")
    complete = (all(record["generations"] == gens for record in records.values())
                and len(cross) == len(DOMAINS) and all(item["donor_updates"] == gens for item in cross.values())
                and all(len(rows) == governance_changes for rows in governance.values())
                and bool(governance) and process_time() <= deadline)
    return {"seed": seed, "complete": complete, "domains": records, "governance": governance,
            "cross": cross, "adamw_calibration": calibration, "ledger": dict(ledger), "cpu_seconds": process_time()-started,
            "source_sha256": source_hashes(), "confirmation_accessed": False}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, required=True, choices=SEEDS)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--cpu-seconds", type=int, default=3420)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/f"seed{args.seed}.json"
    if target.exists():
        raise SystemExit("The seed output already exists. Use a new run directory.")
    started = process_time()
    wall = perf_counter()
    module, digest = load_supplied()
    card = campaign(args.seed, args.output, GroundedWitness(module), 1 if args.smoke else GENS,
                    5 if args.smoke else LONG, started+args.cpu_seconds)
    card["wall_seconds"] = perf_counter()-wall
    card["s5_sha256"] = digest
    card["smoke"] = args.smoke
    dump(target, card)
    print(json.dumps({"complete": card["complete"], "cpu_seconds": card["cpu_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
