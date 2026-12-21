"""Run P2 mechanism, transport, scaling and kernel comparisons on an explicit device."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ptd_p19_suite import (ROOT, TASKS_6, _eval_splits, _get_eval_splits, _sample_task,
                           _save_json, _task_conv_width, _task_offset, build_p19_model)
from sakshi.block_ptd.p15_baselines import MatchedGRULayer, MatchedWrapperLM, RotaryCausalAttentionLayer
from sakshi.block_ptd.p19_baselines import DeltaProductLayer
from sakshi.block_ptd.role_transport import VOCAB as ROLE_VOCAB, adjacent_role_bank, sample_role_transport
from sakshi.block_ptd.tasks import PAD, VOCAB, _holm_adjust, _paired_summary
from sakshi.block_ptd.transport_phase import (TransportablePhaseMemoryLayer, apply_tpm_summary,
    blelloch_inclusive_scan_tpm, diagonal_hard_two_pass, serial_tpm_reference, step_to_summary)


ABLATIONS = ("phase", "no_commit", "no_evidence", "no_hysteresis", "gru", "deltaproduct", "bmru_mul_dt")
TRANSPORT = ("oracle_route", "learned_route", "identity_route", "gru", "attention", "deltaproduct")
SCALE = ("phase", "gru", "attention")
SYSTEMS = ("phase", "gru", "attention", "mamba2", "fla_delta")


class OptimizedMixer(nn.Module):
    def __init__(self, name, width, conv):
        super().__init__()
        self.clock = nn.Linear(1, width, bias=False)
        self.norm = nn.RMSNorm(width)
        self.name = name
        if name == "mamba2":
            from mamba_ssm import Mamba2
            self.mixer = Mamba2(d_model=width, headdim=16, d_state=32, d_conv=conv, expand=2)
        else:
            from fla.layers.gated_deltaproduct import GatedDeltaProduct
            self.mixer = GatedDeltaProduct(hidden_size=width, head_dim=32, num_heads=max(1, width // 32),
                                           expand_v=1, num_householder=2, conv_size=conv)

    def forward(self, x, *, dt_scale=None, valid_mask=None, **_):
        if dt_scale is None:
            dt_scale = x.new_ones((*x.shape[:2], 1))
        h = self.norm(x + self.clock(dt_scale))
        result = self.mixer(h) if self.name == "mamba2" else self.mixer(h, attention_mask=valid_mask)[0]
        return x + result if valid_mask is None else torch.where(valid_mask[..., None], x + result, x)


def build(name, width, conv, *, roles=None, scan="two_pass"):
    vocabulary = ROLE_VOCAB if roles else VOCAB
    if name == "gru":
        hidden = 10 if width == 16 else max(8, round(.84 * width))
        mixer = MatchedGRULayer(width, hidden_dim=hidden, conv_width=conv, dt_input_dim=1)
    elif name == "attention":
        heads = next(count for count in (4, 3, 2, 1) if width % (8 * count) == 0)
        mixer = RotaryCausalAttentionLayer(width, n_heads=heads, dt_input_dim=1)
    elif name in ("mamba2", "fla_delta"):
        mixer = OptimizedMixer(name, width, conv)
    elif name == "deltaproduct" and roles is not None:
        mixer = DeltaProductLayer(width, conv_width=conv)
    elif name in ("deltaproduct", "bmru_mul_dt"):
        return build_p19_model(name, d_model=width, conv_width=conv)[0]
    else:
        transport = name in ("oracle_route", "learned_route", "identity_route")
        bank = adjacent_role_bank(width, roles) if transport else None
        mixer = TransportablePhaseMemoryLayer(
            width, conv_width=conv, use_transport=transport, permutation_bank=bank,
            ste_route=transport, use_commit=name != "no_commit", use_evidence=name != "no_evidence",
            use_hysteresis=name != "no_hysteresis", hard_scan="five_tuple" if transport else scan,
            continuous_commitment=name == "continuous",
        )
    return MatchedWrapperLM(vocabulary, width, mixer, dt_input_dim=1)


def fit_width(name, target, conv):
    # Search parameter counts on the metadata device to avoid initialization or timing side effects.
    with torch.device("meta"):
        counts = {}
        for width in range(32, 385, 8):
            model = build(name, width, conv)
            counts[width] = sum(p.numel() for p in model.parameters())
    width = min(counts, key=lambda candidate: abs(counts[candidate] - target))
    if abs(counts[width] - target) > .08 * target:
        raise ValueError(f"{name} cannot match {target} parameters within 8%: {counts[width]}")
    return width


def phase_arguments(model, mode, tau=.12, routes=None):
    if isinstance(model.mixer, TransportablePhaseMemoryLayer):
        return dict(mode=mode, tau=tau, tau_p=.25, route_ids=routes)
    return {}


def symbolic(args, device):
    cw = _task_conv_width(args.task)
    width = fit_width(args.model, args.target, cw) if args.section == "scale" else 16
    torch.manual_seed(args.seed)
    model = build(args.model, width, cw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, _task_offset(args.task), 20]))
    train_tokens = 0
    train_data = hashlib.sha256()
    start = time.perf_counter()
    for step in range(args.steps):
        progress = step / max(1, args.steps - 1)
        opt.param_groups[0]["lr"] = args.lr * (.55 + .45 * math.cos(math.pi * progress))
        x, dt, qp, y = _sample_task(args.task, rng, args.batch)
        for tensor in (x, dt, qp, y):
            train_data.update(tensor.numpy().tobytes())
        train_tokens += int((x != PAD).sum())
        x, dt, qp, y = (tensor.to(device) for tensor in (x, dt, qp, y))
        logits = model(x, dt_scale=dt, valid_mask=x != PAD,
                       **phase_arguments(model, "soft", tau=.60 - .48 * progress))
        rows = torch.arange(len(x), device=device)
        loss = F.cross_entropy(logits[rows, qp], y[:, 0]) + F.cross_entropy(logits[rows, qp + 1], y[:, 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    sync(device)
    training_s = time.perf_counter() - start
    splits = _get_eval_splits(args.task, args.seed + 100_000, args.eval_size)
    held_data = hashlib.sha256()
    for records in splits.values():
        for tensor in records:
            held_data.update(tensor.numpy().tobytes())
    hard, id_acc, ood = _eval_splits(model, splits, phase_arguments(model, "hard"))
    soft = _eval_splits(model, splits, phase_arguments(model, "soft"))[0]
    stress = {}
    if getattr(args, "extended", False):
        from p2_paired import stress_splits
        extra = stress_splits(args.task, args.seed, args.eval_size // 2)
        digest = hashlib.sha256()
        for records in extra.values():
            for tensor in records:
                digest.update(tensor.numpy().tobytes())
        stress = dict(stress_splits=_eval_splits(model, extra, phase_arguments(model, "hard"))[0],
                      stress_data_sha256=digest.hexdigest())
    return dict(params=sum(p.numel() for p in model.parameters()), active_params=sum(
                p.numel() for p in model.parameters() if p.grad is not None), width=width, conv=cw,
                observed_train_tokens=train_tokens, updates=args.steps, train_s=training_s,
                train_data_sha256=train_data.hexdigest(), held_data_sha256=held_data.hexdigest(),
                final_loss=float(loss.detach()), splits=hard, soft_splits=soft, id_acc=id_acc, ood_mean=ood, **stress)


def transport(args, device):
    torch.manual_seed(args.seed)
    model = build(args.model, 16, 1, roles=args.roles).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, args.roles, 21]))

    def predict(batch, mode, condition, tau=.12):
        x, t, q, y, rdep, pdep, route = (tensor.to(device) for tensor in batch)
        supplied = route if condition == "oracle_route" else torch.zeros_like(route) if condition == "identity_route" else None
        logits = model(x, dt_scale=t, valid_mask=x != 0, **phase_arguments(model, mode, tau, supplied))
        rows = torch.arange(len(x), device=device).unsqueeze(1)
        outputs = logits[rows, q, :2]
        return outputs, y, rdep, pdep, (x, t, route)

    model.train()
    for step in range(args.steps):
        tau = .60 - .48 * (step / max(1, args.steps - 1))
        result, y, *_ = predict(sample_role_transport(rng, args.batch, args.roles), "soft", args.model, tau)
        loss = F.cross_entropy(result.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()

    model.eval()
    evaluation = {}
    with torch.inference_mode():
        for index, (queries, gap, swaps) in enumerate(((4, 2, 2), (8, 12, 5))):
            held = np.random.default_rng(np.random.SeedSequence([args.seed, args.roles, 22, index]))
            batch = sample_role_transport(held, args.eval_size, args.roles, queries=queries, gap=gap, swaps=swaps)
            conditions = [args.model] + (["identity_route"] if args.model in ("learned_route", "oracle_route") else [])
            metrics = {}
            for condition in conditions:
                result, y, rdep, pdep, (x, t, route) = predict(batch, "hard", condition)
                correct = result.argmax(dim=-1) == y
                metrics[condition] = dict(correct=int(correct.sum()), queries=y.numel(),
                    all_queries_correct=int(correct.all(dim=1).sum()), episodes=len(y),
                    transport_subgroup=[int(correct[rdep].sum()), int(rdep.sum())],
                    pending_subgroup=[int(correct[pdep].sum()), int(pdep.sum())])
                if condition == "learned_route":
                    _, *_, chosen = model.mixer._controls(model.embedding(x), t, x != PAD, .25)
                    swap = route > 0
                    metrics[condition]["routing"] = dict(
                        swap_correct=int((chosen[swap] == route[swap]).sum()), swaps=int(swap.sum()),
                        nonidentity_swap=int((chosen[swap] != 0).sum()),
                        false_nonidentity=int((chosen[(x != PAD) & ~swap] != 0).sum()))
            evaluation[f"q{queries}_gap{gap}_swaps{swaps}"] = metrics
    return dict(params=sum(p.numel() for p in model.parameters()), evaluations=evaluation)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(call, args, device):
    for _ in range(args.warmup):
        call()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        call()
        sync(device)
        samples.append((time.perf_counter() - start) * 1e3)
    return dict(samples_ms=samples, median_ms=statistics.median(samples), p95_ms=float(np.quantile(samples, .95)),
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)


def scan(args, device):
    rng = torch.Generator(device=device).manual_seed(args.seed)
    shape = args.batch, args.length, args.width
    def draw():
        return torch.rand(shape, device=device, generator=rng, dtype=torch.float64)

    a = draw().square().masked_fill(draw() < .01, 0)
    b = (1. - a) * (2. * draw() - 1.)
    lo = draw() - .8
    hi = lo + .1 + .7 * draw()
    e0 = b.new_zeros((args.batch, args.width))
    m0 = -torch.ones_like(e0)
    route = torch.arange(args.width, device=device).expand(shape)
    expected_e, expected_m = serial_tpm_reference(route, a, b, lo, hi, e0, m0)
    out = {}
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        controls = tuple(x.to(dtype) for x in (a, b, lo, hi, e0, m0))
        def five_tuple():
            aa, bb, down, up, e, m = controls
            return apply_tpm_summary(blelloch_inclusive_scan_tpm(step_to_summary(route, aa, bb, down, up)), e, m)

        def two_pass():
            return diagonal_hard_two_pass(*controls)

        records = {}
        for name, call in (("five_tuple", five_tuple), ("two_pass", two_pass)):
            e, m = call()
            changed = m != expected_m
            margin = torch.minimum((expected_e - lo).abs(), (expected_e - hi).abs())
            records[name] = dict(e_max_error=float((e - expected_e).abs().max()), flips=int(changed.sum()),
                                 worst_flipped_margin=float(margin[changed].max()) if changed.any() else 0.,
                                 timing=timed(call, args, device) if dtype == torch.float32 else None)
        out[str(dtype)] = records
    if any(row["flips"] or row["e_max_error"] > 1e-11 for row in out["torch.float64"].values()):
        raise RuntimeError("FP64 scan disagrees with the serial reference")
    return out


def systems(args, device):
    if args.model in ("mamba2", "fla_delta") and device.type != "cuda":
        raise ValueError("Selected upstream kernels require CUDA")
    width = fit_width(args.model, args.target, 4)
    torch.manual_seed(args.seed)
    model = build(args.model, width, 4).to(device)
    forward = torch.compile(model) if args.compile else model
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    x = torch.randint(1, VOCAB, (args.batch, args.length), device=device)
    dt = torch.ones((*x.shape, 1), device=device)

    def precision():
        return torch.autocast(device.type, dtype=torch.bfloat16) if args.bf16 else nullcontext()

    def attention():
        if args.model == "attention" and device.type == "cuda":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        return nullcontext()

    @torch.inference_mode()
    def inference():
        with precision(), attention():
            return forward(x, dt_scale=dt, **phase_arguments(model, "hard"))

    def train_step():
        opt.zero_grad(set_to_none=True)
        with precision(), attention():
            scores = forward(x, dt_scale=dt, **phase_arguments(model, "soft"))
            loss = F.cross_entropy(scores[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        return loss.detach()

    model.eval()
    if not torch.isfinite(inference()).all():
        raise ValueError("Non-finite inference")
    prefill = timed(inference, args, device)
    model.train()
    train = timed(train_step, args, device)
    if not torch.isfinite(train_step()):
        raise ValueError("Non-finite training")
    return dict(width=width, params=sum(p.numel() for p in model.parameters()), prefill=prefill, train=train)


def irregular(args, device):
    from p2_physionet import evaluate
    return evaluate(args, device, build, phase_arguments)


def aggregate(args, device):
    required_tasks = TASKS_6[1:]
    by_case = {}
    run_sources = set()
    for path in sorted(args.data_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        config = record.get("settings", {})
        if config.get("section") != "ablate":
            continue
        key = config["model"], config["seed"], config["task"]
        if key in by_case:
            raise ValueError(f"Duplicate ablation row: {key}")
        by_case[key] = record
        run_sources.add(json.dumps(record["source_sha256"], sort_keys=True))
    if len(run_sources) != 1:
        raise ValueError("Choose one nonempty, frozen source cohort")
    seeds = sorted({seed for _, seed, _ in by_case})
    arms = sorted({model for model, _, _ in by_case})
    if len(seeds) < 3 or not set(ABLATIONS).issubset(arms):
        raise ValueError("Aggregation needs at least three seeds and every registered arm")
    for seed in seeds:
        for task in required_tasks:
            try:
                records = [by_case[arm, seed, task] for arm in arms]
            except KeyError as error:
                raise ValueError(f"Incomplete matched ablation cohort: {error}") from error
            fields = ("train_data_sha256", "held_data_sha256", "updates", "observed_train_tokens", "conv")
            if any("stress_data_sha256" in r["metrics"] for r in records):
                fields += ("stress_data_sha256",)
            for field in fields:
                if len({r["metrics"][field] for r in records}) != 1:
                    raise ValueError(f"Unpaired {field} for seed {seed} and {task}")
            for field in ("lr", "eval_size", "batch", "device"):
                if len({r["settings"][field] for r in records}) != 1:
                    raise ValueError(f"Unmatched {field} for seed {seed} and {task}")
            for name in ("no_commit", "no_evidence", "no_hysteresis"):
                if by_case[name, seed, task]["metrics"]["params"] != records[arms.index("phase")]["metrics"]["params"]:
                    raise ValueError(f"Unmatched parameter allocation: {name}")
    scores = {arm: [float(np.mean([by_case[arm, seed, task]["metrics"]["ood_mean"] for task in required_tasks]))
                    for seed in seeds] for arm in arms}
    contrasts = {arm: _paired_summary(scores["phase"], values, m_family=len(arms) - 1)
                 for arm, values in scores.items() if arm != "phase"}
    for metric, output_name in (("p_t_unadj", "p_t_holm"), ("p_sign_flip", "p_sign_flip_holm")):
        for arm, p in _holm_adjust({arm: row[metric] for arm, row in contrasts.items()}).items():
            contrasts[arm][output_name] = p
    task_scores = {}
    for arm in arms:
        task_scores[arm] = {}
        for task in required_tasks:
            rows = [by_case[arm, seed, task]["metrics"] for seed in seeds]
            task_scores[arm][task] = {
                field: {split: float(np.mean([row[field][split] for row in rows]))
                        for split in rows[0].get(field, {})}
                for field in ("splits", "stress_splits")}
    return dict(seeds=seeds, rows=len(by_case), per_seed_macro_ood=scores, contrasts=contrasts,
                mean_task_splits=task_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("section", choices=("ablate", "scan", "transport", "irregular", "scale", "systems", "aggregate", "cpu_profile"))
    parser.add_argument("--model", default="phase")
    parser.add_argument("--task", choices=TASKS_6[1:], default="combined_evidence")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--length", type=int, default=768)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--lr", type=float, default=.015)
    parser.add_argument("--eval-size", type=int, default=192)
    parser.add_argument("--roles", type=int, choices=(4, 8), default=4)
    parser.add_argument("--target", type=int, choices=(100000, 500000, 1000000), default=100000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--extended", action="store_true", help="Add paired extrapolation and contradiction evaluations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    options = dict(ablate=(*ABLATIONS, "continuous"), scan=(), aggregate=(), transport=TRANSPORT,
                   irregular=("phase", "no_commit", "no_hysteresis", "continuous", "gru", "attention"),
                   scale=SCALE, systems=SYSTEMS, cpu_profile=ABLATIONS)
    if options[args.section] and args.model not in options[args.section]:
        parser.error(f"Choose one of {options[args.section]} for {args.section}")
    if (min(args.length, args.width, args.batch, args.steps, args.eval_size, args.repeats, args.threads) < 1
            or args.length < 2 or args.seed < 0 or args.lr <= 0 or args.warmup < 0 or args.output.exists()):
        parser.error("Expected valid positive run settings and a fresh output path")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Requested CUDA is unavailable")
    if args.section == "cpu_profile" and args.device != "cpu":
        parser.error("This profile measures a standalone CPU process")
    if args.extended and (args.section != "ablate" or args.eval_size < 8 or args.eval_size % 8):
        parser.error("Extended ablations require an evaluation size divisible by eight")
    if args.section in ("irregular", "aggregate") and args.data_dir is None:
        parser.error("Provide the input directory with --data-dir")
    if args.section == "systems" and args.device == "cuda" and not args.bf16 and args.model in (
            "attention", "fla_delta"):
        parser.error("The requested optimized CUDA kernels require the shared --bf16 precision mode")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = vars(args).copy()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    files = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "scripts").glob("*.py"))]
    code = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    packages = {"torch": torch.__version__, "numpy": np.__version__}
    for name in ("mamba-ssm", "flash-linear-attention", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    from p2_paired import cpu_profile
    runners = dict(ablate=symbolic, scale=symbolic, scan=scan, transport=transport, systems=systems,
                   irregular=irregular, aggregate=aggregate,
                   cpu_profile=lambda args, device: cpu_profile(args, device, build, phase_arguments, timed))
    result = dict(settings=settings, source_commit=git, source_sha256=code, python=platform.python_version(),
                  packages=packages, cuda=torch.version.cuda, host=platform.node(),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  slurm_job=os.environ.get("SLURM_JOB_ID"), metrics=runners[args.section](args, device))
    _save_json(args.output, result)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
