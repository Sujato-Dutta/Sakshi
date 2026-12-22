"""CPU learnability pilot on raw, multiplexed sensor observations and cue events."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ptd_p19_suite import ROOT, _save_json
from sakshi.block_ptd.null_phase import cubic_flow, piecewise_flow


NODES = 12
SEEDS = (1501, 1502, 1503)
ARMS = ("null_cubic", "null_piecewise", "soft", "gru", "transformer")
SPLITS = dict(clean=(3, 12, .23), new_count=(4, 12, .23), short_history=(4, 7, .23), noisy=(4, 14, .34))


class Episode(NamedTuple):
    read_address: torch.Tensor
    read_value: torch.Tensor
    read_confidence: torch.Tensor
    cue_address: torch.Tensor
    cue_value: torch.Tensor
    cue_confidence: torch.Tensor
    target: torch.Tensor
    changed: torch.Tensor
    membership: torch.Tensor


def sample(rng, batch, count, frames, noise):
    """Only sensor readings and cue events are available to a model at inference."""
    rows = []
    for _ in range(batch):
        group = rng.permutation(np.repeat(np.arange(count), NODES // count))
        signs = rng.choice([-1., 1.], size=(frames, count))
        quality = rng.integers(0, 2, size=(frames, NODES))
        readings = signs[:, group] * np.where(rng.random(quality.shape) < np.where(quality, .04, noise), -1., 1.)
        order = np.argsort(rng.uniform(size=quality.shape), axis=1)
        revise, protect = rng.choice(count, 2, replace=False)
        cue_address = np.array([rng.choice(np.flatnonzero(group == k)) for k in (revise, protect)])
        cue_sign = -signs[-1, [revise, protect]]
        cue_quality = np.array([rng.uniform(.78, 1.), rng.uniform(.08, .68)])
        shuffle = rng.permutation(2)
        target = signs[-1, group] * np.where(group == revise, -1., 1.)
        rows.append((order, np.take_along_axis(readings, order, axis=-1), np.take_along_axis(quality, order, axis=-1),
                     cue_address[shuffle], cue_sign[shuffle], cue_quality[shuffle], (target + 1.) / 2., group == revise, group))
    return Episode(*(torch.as_tensor(np.stack(item), dtype=dtype) for item, dtype in zip(zip(*rows, strict=True),
        (torch.long, torch.float32, torch.float32, torch.long, torch.float32, torch.float32,
         torch.float32, torch.bool, torch.long), strict=True)))


def hard_partition(similarity, threshold):
    """Connected components of the inferred affinity, with uniform extraction."""
    adjacent = (similarity >= threshold).to(similarity.dtype)
    identity = torch.eye(similarity.size(-1), device=similarity.device, dtype=similarity.dtype)
    adjacent = torch.maximum(adjacent, identity)
    for _ in range((similarity.size(-1) - 1).bit_length()):
        adjacent = (adjacent @ adjacent > 0.).to(similarity.dtype)
    return adjacent / adjacent.sum(-1, keepdim=True)


class SequenceMemory(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.sensor_weight = nn.Parameter(torch.zeros(()))
        self.threshold = nn.Parameter(torch.tensor(.6))
        self.write_threshold = nn.Parameter(torch.zeros(()))
        self.write_gain = nn.Parameter(torch.tensor(2.))
        self.temperature = nn.Parameter(torch.tensor(2.))
        self.read_scale = nn.Parameter(torch.tensor(1.))

    def forward(self, address, value, confidence, cues, cue_value, cue_confidence, *, identity=False, trace=False):
        observations = torch.zeros_like(value).scatter(-1, address, value)
        quality = torch.zeros_like(confidence).scatter(-1, address, confidence)
        weight = (1. + 3. * self.sensor_weight.sigmoid() * quality).sqrt()
        trace_vectors = F.normalize((observations * weight).transpose(-1, -2), dim=-1)
        similarity = trace_vectors @ trace_vectors.transpose(-1, -2)
        threshold = .35 + .55 * self.threshold.sigmoid()
        affinity = ((similarity - threshold) * (6. + 8. * self.temperature.sigmoid())).sigmoid()
        identity_matrix = torch.eye(NODES, dtype=similarity.dtype, device=similarity.device)
        affinity = torch.maximum(affinity, identity_matrix)
        smooth = affinity / affinity.sum(-1, keepdim=True)
        if identity:
            hard = identity_matrix.expand_as(smooth)
            projector = hard
        elif self.arm == "soft":
            hard = None
            projector = smooth
        else:
            hard = hard_partition(similarity, threshold)
            projector = hard + (smooth - smooth.detach()) if self.training else hard

        previous = (projector @ (observations[:, -1] * weight[:, -1]).unsqueeze(-1)).squeeze(-1)
        prior_weight = (projector @ weight[:, -1].unsqueeze(-1)).squeeze(-1)
        previous = previous / prior_weight
        reliability = ((cue_confidence - (.25 + .65 * self.write_threshold.sigmoid())) *
                       (4. + 12. * self.write_gain.sigmoid())).sigmoid()
        writes = (reliability >= .5).to(reliability.dtype)
        if self.training:
            writes = writes + (reliability - reliability.detach())
        effect = projector.gather(-1, cues[:, None, :].expand(-1, NODES, -1))
        conductance = effect * writes.unsqueeze(1)
        mass = conductance.sum(-1)
        soft_gate = (mass * NODES).clamp(0., 1.)
        if self.arm == "soft":
            committed = soft_gate
        else:
            committed = (mass > 0.).to(mass.dtype)
            if self.training:
                committed = committed + (soft_gate - soft_gate.detach())
        # The safe denominator at a hold avoids a gradient singularity when there is no accepted cue.
        revised = (conductance * cue_value.unsqueeze(1)).sum(-1) / mass.clamp_min(1. / NODES)
        next_state = previous + committed * (revised - previous)
        if self.arm == "null_cubic":
            next_state = cubic_flow(next_state, .35, .8)
        elif self.arm == "null_piecewise":
            next_state = piecewise_flow(next_state, .35, .8)
        logits = (1. + 5. * self.read_scale.sigmoid()) * next_state
        return (logits, hard) if trace else logits


class SequenceBaseline(nn.Module):
    def __init__(self, arm, width=24):
        super().__init__()
        self.arm = arm
        self.entity = nn.Embedding(NODES, width)
        self.observation = nn.Linear(4, width)
        self.encoder = (nn.GRU(width, width, batch_first=True) if arm == "gru" else
                        nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0., batch_first=True))
        self.readout = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, address, value, confidence, cues, cue_value, cue_confidence, *, trace=False):
        batch, frames, n = address.shape
        location = torch.cat((address.flatten(1), cues), dim=1)
        sign = torch.cat((value.flatten(1), cue_value), dim=1)
        quality = torch.cat((confidence.flatten(1), cue_confidence), dim=1)
        cue = torch.zeros_like(sign)
        cue[:, -2:] = 1.
        # Time is read from the sequence order and its observable acquisition frames.
        timecode = torch.arange(frames, device=location.device).repeat_interleave(n) / max(1, frames - 1)
        timecode = F.pad(timecode, (0, 2), value=1.).expand(batch, -1)
        state = self.entity(location) + self.observation(torch.stack((sign, quality, cue, timecode), dim=-1))
        encoded = self.encoder(state)
        if self.arm == "gru":
            encoded = encoded[0]
        query = self.entity(torch.arange(n, device=location.device)).expand(batch, -1, -1)
        decoded, _ = self.readout(query, encoded, encoded, need_weights=False)
        logits = self.head(decoded + query).squeeze(-1)
        return (logits, None) if trace else logits


@torch.inference_mode()
def evaluate(model, seed):
    result = {}
    for i, (split, (count, frames, noise)) in enumerate(SPLITS.items()):
        rng = np.random.default_rng(np.random.SeedSequence([75032, seed, i]))
        episode = sample(rng, 256, count, frames, noise)
        logits, projector = model(*episode[:6], trace=True)
        correct = (logits >= 0.) == episode.target.bool()
        row = dict(revision=float(correct[episode.changed].float().mean()),
                   protected=float(correct[~episode.changed].float().mean()),
                   exact=float(correct.all(-1).float().mean()))
        if projector is not None:
            partition = episode.membership[:, None, :] == episode.membership[:, :, None]
            row["partition_exact"] = float(((projector > 0.) == partition).flatten(1).all(-1).float().mean())
            count_est = projector.diagonal(dim1=-2, dim2=-1).sum(-1).round()
            row["count_exact"] = float((count_est == count).float().mean())
            identity = model(*episode[:6], identity=True) >= 0.
            row["identity_revision"] = float((identity == episode.target.bool())[episode.changed].float().mean())
        result[split] = row
    return result


def fit(arm, seed, steps):
    torch.manual_seed(seed)
    model = SequenceBaseline(arm) if arm in ("gru", "transformer") else SequenceMemory(arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.012)
    rng = np.random.default_rng(np.random.SeedSequence([689072, seed]))
    digest = hashlib.sha256()
    start = time.perf_counter()
    for step in range(steps):
        count = int(rng.choice([2, 3]))
        frames = int(rng.integers(9, 14))
        batch = sample(rng, 32, count, frames, .23)
        for field in batch:
            digest.update(field.numpy().tobytes())
        progress = step / max(1, steps - 1)
        optimizer.param_groups[0]["lr"] = .012 * (.4 + .6 * math.cos(progress * math.pi / 2.))
        logits = model(*batch[:6])
        loss = F.binary_cross_entropy_with_logits(logits, batch.target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    elapsed = time.perf_counter() - start
    return dict(seed=seed, arm=arm, params=sum(p.numel() for p in model.parameters() if p.grad is not None),
                training_sha256=digest.hexdigest(), training_s=elapsed, fit_loss=float(loss.detach()),
                metrics=evaluate(model.eval(), seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M5 raw-sequence memory pilot (historical P5 runner)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=320)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Use a positive training size and fresh output path")
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        paired = [fit(arm, seed, args.steps) for arm in ARMS]
        if len({entry["training_sha256"] for entry in paired}) != 1:
            raise ValueError("Unpaired training observations")
        rows.extend(paired)
        print(f"Completed M5 CPU pilot seed {seed}", flush=True)
    summary = {}
    for arm in ARMS:
        matching = [entry for entry in rows if entry["arm"] == arm]
        summary[arm] = {case: {k: statistics.mean(entry["metrics"][case][k] for entry in matching) for k in metrics}
                        for case, metrics in matching[0]["metrics"].items()}
    _save_json(args.output, dict(stage="M5", historical_stage="P5", subsystem="memory",
                                 seeds=SEEDS, steps=args.steps, torch=torch.__version__, rows=rows, means=summary,
                                 source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
