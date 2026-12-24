"""Profile approved neural arms using training data and real environment calls."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess

import numpy as np
import torch
from torch.nn import functional as F

from sakshi.general import ARMS, SLOTS, SharedCore, TextAdapter, residual_effect
from stage1_general_packets import Packets


class BrokerClient:
    def __init__(self, script, python, data, upstream, source, log, extra=()):
        self.log = log.open("w", encoding="utf-8")
        command = [python, str(script), "--data", str(data), "--upstream", str(upstream),
                   "--ada-source", str(source), *extra]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYGAME_HIDE_SUPPORT_PROMPT="1")
        if "SAKSHI_BROKER_PYTHONPATH" in environment:
            environment["PYTHONPATH"] = environment["SAKSHI_BROKER_PYTHONPATH"]
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=environment)
        status = self.child.stdout.readline()
        if not status or not json.loads(status).get("ready"):
            self.close()
            raise RuntimeError(f"Training-only evaluator could not start. See {log}")
        self.metadata = json.loads(status)

    def __call__(self, operation, *arguments):
        self.child.stdin.write(json.dumps((operation, arguments), separators=(",", ":")) + "\n")
        self.child.stdin.flush()
        reply = self.child.stdout.readline()
        if not reply:
            raise RuntimeError(f"Training-only evaluator stopped during {operation}")
        return json.loads(reply)

    def close(self):
        if self.child.poll() is None:
            self.child.stdin.write('["stop",[]]\n')
            self.child.stdin.flush()
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.terminate()
                self.child.wait()
        self.log.close()


def probe_choices(logits, picks=None):
    """Plackett–Luce sampling and the exact log probability under replay."""
    taken = []
    remaining = logits
    likelihood = logits.new_zeros(logits.shape[0])
    for position in range(8):
        categorical = torch.distributions.Categorical(logits=remaining.float(), validate_args=False)
        choice = categorical.sample() if picks is None else picks[:, position]
        likelihood = likelihood + categorical.log_prob(choice)
        remaining = remaining.scatter(1, choice.unsqueeze(-1), -torch.inf)
        taken.append(choice)
    return torch.stack(taken, dim=1), likelihood


def forecast_loss(out, event):
    error = F.smooth_l1_loss(out.forecast.float(), event.forecast_target, reduction="none").mean(-1)
    return (error * event.target_mask).sum() / event.target_mask.sum().clamp_min(1)


def ppo_loss(log_probability, old_log_probability, advantage, value, returns, entropy):
    ratio = (log_probability - old_log_probability.detach()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
    return -surrogate.mean() + .5 * F.mse_loss(value, returns) - .01 * entropy.mean()


def generalized_advantage(reward, value, completed, final):
    carry = torch.zeros_like(final)
    estimates = []
    next_value = final
    for r, v, done in zip(reversed(reward), reversed(value), reversed(completed)):
        mask = (~done).float()
        carry = r + .99 * next_value * mask - v + .99 * .95 * mask * carry
        estimates.append(carry)
        next_value = v
    advantage = torch.stack(list(reversed(estimates)))
    return (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-5), advantage + torch.stack(value)


class Campaign:
    def __init__(self, arm, device, data, broker, lanes, smoke):
        self.device, self.broker, self.data = device, broker, data
        self.model = SharedCore(arm).to(device)
        self.packets = Packets(device)
        self.lanes, self.smoke = lanes, smoke
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=.01)
        self.timing, self.count = defaultdict(float), defaultdict(int)
        self.deadline = float(os.environ.get("SAKSHI_PROFILE_DEADLINE", "inf"))

    def guard_time(self):
        from time import time
        if time() >= self.deadline:
            raise TimeoutError("A100 profile self-deadline reached")

    def amp(self):
        if self.device.type == "cuda" and self.model.arm != "gru":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        # cuDNN RNN BF16 support varies by build. Use and report the verified
        # FP32 GRU route without changing the comparison model.
        return nullcontext()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def clock(self, name, function, *args):
        self.guard_time()
        self.sync()
        start = perf_counter()
        value = function(*args)
        self.sync()
        self.timing[name] += perf_counter() - start
        self.count[f"{name}_calls"] += 1
        return value

    def update(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()
        return float(loss.detach())

    def apply(self, event, domain, state):
        self.count[f"{domain}_forward_packets"] += event.payload.shape[0]
        with self.amp():
            return self.model(event, domain, state, unpadded=bool(event.visible.all()))

    def score(self, out, query, candidates):
        with self.amp():
            return self.model.score(out, query, candidates)

    def produce_ada(self, state, arrived, candidate_indices):
        memory = self.apply(arrived, "ada", state)
        probe, scalar = self.score(memory, [SLOTS], candidate_indices)
        probe = probe[:, 0].float().masked_fill(~arrived.visible[:, 1:], -torch.inf)
        return probe, scalar[:, 0, 0].float()

    def ada_rollout(self, first, windows):
        candidate = self.clock("ada_environment", self.broker, "ada_reset", self.lanes, first)
        tracks, recurrent = [], None
        for index in range(windows):
            def collect():
                candidate_event, indices = self.packets.ada_candidates(candidate)
                with torch.no_grad():
                    logits, value = self.produce_ada(recurrent, candidate_event, indices)
                    choices, probe_log = probe_choices(logits)
                return candidate_event, indices, value, choices, probe_log

            candidate_event, indices, value, choices, probe_log = self.clock("ada_rollout_policy", collect)
            reply = self.clock("ada_environment", self.broker, "ada_probe", choices.tolist())

            def decide():
                observed = self.packets.ada_feedback(reply)
                ephemeral = self.packets.ada_actions(reply)
                with torch.no_grad():
                    permitted = self.apply(observed, "ada", recurrent)
                    predictions = self.apply(ephemeral, "ada", permitted.state)
                    queries = list(range(SLOTS, SLOTS + 8))
                    logits, _ = self.score(predictions, queries, list(range(SLOTS + 8, SLOTS + 12)))
                    distribution = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
                    action = distribution.sample()
                return observed, ephemeral, permitted.state, action, distribution.log_prob(action).sum(1)

            observed, ephemeral, predecision, actions, actions_log = self.clock("ada_rollout_policy", decide)
            reward = self.clock("ada_environment", self.broker, "ada_action", actions.tolist())
            reward_event = self.packets.ada_reward(reward)
            with torch.no_grad():
                recurrent = self.clock("ada_rollout_policy", self.apply, reward_event, "ada", predecision).state
            tracks.append((candidate_event, indices, choices, probe_log, observed, ephemeral, actions,
                           actions_log, reward_event, torch.tensor(reward, device=self.device), value))
            if index + 1 < windows:
                candidate = self.clock("ada_environment", self.broker, "ada_candidates")
        self.count["ada_windows"] += windows * self.lanes
        self.count["ada_episodes"] += self.lanes if windows == 12 else 0
        return tracks

    def ada(self):
        windows = 2 if self.smoke else 12
        for i in range(1 if self.smoke else 3):
            tracks = self.ada_rollout(i * self.lanes, windows)
            # One recurrent replay per measured optimizer step. A full Ada
            # episode has 12 windows, so this stays inside the 16-window cap.
            self.clock("ada_optimizer", self.ada_optimize, tracks)

            def evaluate():
                with torch.no_grad():
                    first, inds = tracks[0][:2]
                    self.produce_ada(None, first, inds)

            self.clock("ada_scoring_forward", evaluate)

    def ada_objective(self, tracks):
        rewards = [row[-2] for row in tracks]
        values = [row[-1] for row in tracks]
        complete = [torch.zeros_like(r, dtype=torch.bool) for r in rewards]
        complete[-1].fill_(True)
        normalized, returns = generalized_advantage(rewards, values, complete, torch.zeros_like(values[-1]))
        state, objective = None, []
        for i, (event, indices, probes, old_probe, observed, ephemeral, actions, old_action,
                reward_event, reward, old_value) in enumerate(tracks):
            logits, value = self.produce_ada(state, event, indices)
            _, likelihood = probe_choices(logits, probes)
            observation = self.apply(observed, "ada", state)
            prediction = self.apply(ephemeral, "ada", observation.state)
            outcome, _ = self.score(prediction, list(range(SLOTS, SLOTS + 8)), list(range(SLOTS + 8, SLOTS + 12)))
            categorical = torch.distributions.Categorical(logits=outcome.float(), validate_args=False)
            transition = self.apply(reward_event, "ada", observation.state)
            state = transition.state
            utility, _ = self.score(observation, list(range(SLOTS, SLOTS + 8)), list(range(SLOTS + 8, SLOTS + 12)))
            utility_loss = F.smooth_l1_loss(utility.float(), observed.payload[:, :8, 32:36])
            loss = ppo_loss(likelihood + categorical.log_prob(actions).sum(1), old_probe + old_action,
                            normalized[i], value, returns[i], categorical.entropy().sum(1))
            objective.append(loss + .1 * (forecast_loss(observation, observed) + forecast_loss(transition, reward_event))
                             + utility_loss)
        self.count["ada_optimization_windows"] += len(tracks) * self.lanes
        return torch.stack(objective).mean()

    def ada_optimize(self, tracks):
        return self.update(self.ada_objective(tracks))

    def mini(self):
        steps = 2 if self.smoke else 16
        rounds = 1 if self.smoke else 8
        observations = self.clock("minigrid_environment", self.broker, "mini_reset", self.lanes, 0)
        previous_rewards, state = [0.] * self.lanes, None
        for _ in range(rounds):
            track, starting_state = [], state
            for _ in range(steps):
                event = self.packets.minigrid(observations, previous_rewards)

                def choose():
                    with torch.no_grad():
                        out = self.apply(event, "minigrid", state)
                        decision, values = self.score(out, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))
                        dist = torch.distributions.Categorical(logits=decision[:, 0].float(), validate_args=False)
                        action = dist.sample()
                    return action, dist.log_prob(action), values[:, 0, 0].float(), out.state

                action, likelihood, value, written = self.clock("minigrid_rollout_policy", choose)
                reply = self.clock("minigrid_environment", self.broker, "mini_step", action.tolist())
                previous_rewards = [row["reward"] for row in reply]
                done = torch.tensor([row["done"] for row in reply], dtype=torch.bool, device=self.device)
                observations = [row["next"] for row in reply]
                reset = self.model.initial(self.lanes).detach()
                state = torch.where(done[:, None, None], reset, written)
                track.append((event, action, likelihood, value, done, torch.tensor(previous_rewards, device=self.device)))
            with torch.no_grad():
                horizon = self.apply(self.packets.minigrid(observations, previous_rewards), "minigrid", state)
                _, next_value = self.score(horizon, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))
            self.count["minigrid_transitions"] += steps * self.lanes
            starting = None if starting_state is None else starting_state.detach()
            self.clock("minigrid_optimizer", self.mini_optimize, track, starting, next_value[:, 0, 0].float())

        def evaluate():
            with torch.no_grad():
                for row in track:
                    out = self.apply(row[0], "minigrid", state)
                    self.score(out, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))

        self.clock("minigrid_scoring_forward", evaluate)

    def mini_objective(self, track, state, final_value):
        normalized, targets = generalized_advantage([row[-1] for row in track], [row[3] for row in track],
                                                    [row[4] for row in track], final_value)
        objective = []
        for i, (event, action, likelihood, _, done, _) in enumerate(track):
            out = self.apply(event, "minigrid", state)
            logits, value = self.score(out, [SLOTS], list(range(SLOTS + 50, SLOTS + 57)))
            distribution = torch.distributions.Categorical(logits=logits[:, 0].float(), validate_args=False)
            ppo = ppo_loss(distribution.log_prob(action), likelihood, normalized[i], value[:, 0, 0].float(),
                           targets[i], distribution.entropy())
            objective.append(ppo + .1 * forecast_loss(out, event))
            state = torch.where(done[:, None, None], self.model.initial(self.lanes), out.state)
        self.count["minigrid_optimization_transitions"] += self.lanes * len(track)
        return torch.stack(objective).mean()

    def mini_optimize(self, track, state, final_value):
        return self.update(self.mini_objective(track, state, final_value))

    def clrs(self):
        with np.load(self.data / "clrs_profile.npz", allow_pickle=False) as archive:
            algorithms = defaultdict(dict)
            for field in archive.files:
                algorithm, name = field.split("/")
                algorithms[algorithm][name] = archive[field]
        for i, (algorithm, variables) in enumerate(algorithms.items()):
            for attempt in range(1 if self.smoke else 8):
                self.clock("clrs_optimizer", self.clrs_pass, algorithm, variables, i + attempt, True)
            self.clock("clrs_scoring_forward", self.clrs_pass, algorithm, variables, i, False)

    def clrs_pass(self, algorithm, variables, first, train):
        samples = list(range(first, first + self.lanes))
        with torch.set_grad_enabled(train):
            loss = self.clrs_objective(algorithm, variables, samples)
        self.count["clrs_training_presentations" if train else "clrs_scoring_presentations"] += self.lanes
        return self.update(loss) if train else float(loss)

    def clrs_objective(self, algorithm, variables, samples):
        event, indices = self.packets.clrs(algorithm, variables, samples)
        out = self.apply(event, "clrs", None)
        logits, scalars = self.score(out, indices, indices)
        fields = []
        for name, values in variables.items():
            if name.startswith("output_"):
                target = torch.from_numpy(values[samples]).to(self.device)
                if name == "output_topo_head":
                    fields.append(F.cross_entropy(logits.mean(1).float(), target.argmax(1)))
                elif name == "output_selected":
                    fields.append(F.binary_cross_entropy_with_logits(scalars[..., 2].float(), target.float()))
                else:
                    fields.append(F.cross_entropy(logits.float().transpose(1, 2), target.long()))
        return torch.stack(fields).mean() + .1 * forecast_loss(out, event)

    def text(self):
        card = json.loads((self.data / "clutrr_profile.json").read_text(encoding="utf-8"))
        if card["training_only"] is not True:
            raise ValueError("CLUTRR profiling can only use training support rows")
        labels = sorted(map(int, card["labels"]))
        schemes = [("trained_route", self.model, False)]
        if self.model.arm == "full":
            random_core = SharedCore("full").to(self.device)
            schemes.extend([("random_frozen", random_core, False), ("random_without_state", random_core, True)])
        for name, core, reset in schemes:
            core.eval().requires_grad_(False)
            adapter = TextAdapter().to(self.device)
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
            for chunk in range(1 if self.smoke else 3):
                fit = card["fit"][chunk * 4:(chunk + 1) * 4]
                self.clock(f"clutrr_{name}_fit", self.text_pass, core, adapter, labels, reset, optimizer, fit)
            score = card["score"][:1 if self.smoke else 16]
            self.clock(f"clutrr_{name}_scoring", self.text_pass, core, adapter, labels, reset, None, score)
            self.count[f"clutrr_{name}_fit_examples"] = 4 if self.smoke else 12
            self.count[f"clutrr_{name}_score_examples"] = len(score)

    def text_pass(self, model, adapter, labels, reset, optimizer, rows):
        if model.arm == "gru":
            # cuDNN retains the activations for input gradients only in training
            # mode. These GRUs have zero dropout and all core weights stay frozen.
            for block in model.blocks:
                block.recurrent.train(optimizer is not None)
        losses = []
        with torch.set_grad_enabled(optimizer is not None), self.amp():
            for row in rows:
                state = None
                for packet in self.packets.text(row, labels):
                    self.count["clutrr_forward_packets"] += 1
                    out = model(packet, "clutrr", state, adapter=adapter, state_disabled=reset, unpadded=True)
                    state = out.state
                scores, _ = model.score(out, [SLOTS], list(range(SLOTS + 1, SLOTS + 1 + len(labels))))
                target = torch.tensor([labels.index(row["target"])], device=self.device)
                losses.append(F.cross_entropy(scores[:, 0].float(), target))
            loss = torch.stack(losses).mean()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return float(loss.detach())


def check_causality(device):
    torch.manual_seed(24100)
    factory = Packets(device)
    observations = [{"image": [[[1, 2, 3] for _ in range(7)] for _ in range(7)], "direction": 1,
                     "mission": "memory"}]
    first = factory.minigrid(observations, [0.])
    later = factory.minigrid(observations, [.5])
    actor = SharedCore("full").to(device)
    base = actor.initial(1)
    base.retain_grad()
    previous = actor(first, "minigrid", base)
    previous.state.retain_grad()
    advanced = actor(later, "minigrid", previous.state)
    q, c = [SLOTS], list(range(SLOTS + 50, SLOTS + 57))
    ordinary, _ = actor.score(advanced, q, c)
    with torch.no_grad():
        interventions = actor(later, "minigrid", previous.state, suppress_residual=True)
        ablated, _ = actor.score(interventions, q, c)
        effects = residual_effect(advanced, interventions, ordinary, ablated)
    F.cross_entropy(ordinary[:, 0], torch.tensor([3], device=device)).backward()
    gradients = {"state": base.grad, "previous_event_state": previous.state.grad,
                 "gate": actor.gate.weight.grad, "innovation": actor.innovation.weight.grad,
                 "forecast": actor.forecast_attention.in_proj_weight.grad,
                 "tied_reasoner": actor.blocks[2].attn.in_proj_weight.grad}
    magnitudes = {name: float(gradient.norm().detach()) for name, gradient in gradients.items()}
    if not all(np.isfinite(value) and value > 0 for value in magnitudes.values()):
        raise ValueError(f"Output gradients do not exercise the recurrent revision path: {magnitudes}")
    conventional = SharedCore("observation_only").to(device).eval()
    with torch.no_grad():
        conventional.load_state_dict(actor.state_dict())
        a = conventional(later, "minigrid", previous.state)
        conventional.forecast_norm.bias.add_(1.)
        b = conventional(later, "minigrid", previous.state)
        assert torch.equal(a.state, b.state) and not torch.equal(a.forecast, b.forecast)
        hidden_a = factory.ada_actions([{"current_cases": [[-.8] * 8] * 8}])
        hidden_b = factory.ada_actions([{"current_cases": [[.8] * 8] * 8}])
        kept = previous.state.detach().clone()
        ephemeral_a = actor(hidden_a, "ada", kept)
        next_a = actor(factory.ada_reward([.4]), "ada", kept)
        ephemeral_b = actor(hidden_b, "ada", kept)
        next_b = actor(factory.ada_reward([.4]), "ada", kept)
        assert not torch.equal(ephemeral_a.state, ephemeral_b.state)
        assert torch.equal(kept, previous.state.detach()) and torch.equal(next_a.state, next_b.state)
    return {"task_only_gradient_norm": magnitudes, "same_state_residual_effect": {
        key: value.detach().cpu().tolist() for key, value in effects.items()},
        "ada_hidden_context_ephemeral_fixture": True, "observation_only_forecast_invariance": True}


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(24100)
    device = torch.device(args.device)
    if device.type == "cuda" and (not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(device)):
        raise RuntimeError("A100 profiling requires an available A100 device")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    start = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.causal_only:
        print(json.dumps(check_causality(device), indent=2))
        return
    broker = BrokerClient(Path(__file__).with_name("stage1_general_broker.py"), args.cpu_python, args.data,
                          args.upstream, args.ada_source, args.out.with_suffix(".broker.log"))
    try:
        job = Campaign(args.arm, device, args.data, broker, args.lanes, args.smoke)
        job.ada()
        job.clrs()
        job.mini()
        job.text()
        result = {"arm": args.arm, "staging": "training_only", "smoke": args.smoke, "lanes": args.lanes,
                  "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  "precision": "fp32" if args.arm == "gru" or device.type == "cpu" else "amp_bf16",
                  "torch": str(torch.__version__), "time_seconds": job.timing, "counts": job.count,
                  "packet_histograms": job.packets.hist, "elapsed_seconds": perf_counter() - start,
                  "core_parameters": sum(p.numel() for p in job.model.parameters()),
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                  "broker_metadata": broker.metadata}
        if args.arm == "full":
            result["causal_preflight"] = check_causality(device)
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.out)
    finally:
        broker.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="full")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--ada-source", type=Path)
    parser.add_argument("--cpu-python", default=os.sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--causal-only", action="store_true")
    run(parser.parse_args())
