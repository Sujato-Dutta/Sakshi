"""Public PhysioNet 2012 mortality benchmark with a fixed external test set."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import tarfile

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F


FIELDS = tuple(sorted("""
Age Gender Height ICUType Weight Albumin ALP ALT AST Bilirubin BUN Cholesterol Creatinine DiasABP
FiO2 GCS Glucose HCO3 HCT HR K Lactate Mg MAP MechVent Na NIDiasABP NIMAP NISysABP PaCO2 PaO2
pH Platelets RespRate SaO2 SysABP Temp TroponinI TroponinT Urine WBC
""".split()))
FIELD_INDEX = {value: index for index, value in enumerate(FIELDS)}
FEATURES = 2 * len(FIELDS) + 1


def records(data, split):
    archive = data / f"set-{split}.tar.gz"
    outcomes = data / f"Outcomes-{split}.txt"
    with outcomes.open(newline="", encoding="utf-8-sig") as handle:
        labels = {int(row["RecordID"]): int(row["In-hospital_death"]) for row in csv.DictReader(handle)}
    series = {}
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            name = Path(member.name)
            if not member.isfile() or name.suffix != ".txt" or not name.stem.isdecimal():
                continue
            if member.size > 2_000_000:
                raise ValueError(f"Unexpected record size in {archive.name}")
            identifier = int(name.stem)
            if identifier in series:
                raise ValueError(f"Duplicate record in {archive.name}")
            stream = io.TextIOWrapper(handle.extractfile(member), encoding="utf-8-sig", newline="")
            visits = defaultdict(dict)
            for row in csv.DictReader(stream):
                variable = row["Parameter"]
                if variable == "RecordID":
                    if int(float(row["Value"])) != identifier:
                        raise ValueError("Record identifier differs from member name")
                    continue
                if variable not in FIELD_INDEX:
                    raise ValueError(f"Unknown published observation field {variable!r}")
                value = float(row["Value"])
                hours, minutes = map(int, row["Time"].split(":"))
                minute = 60 * hours + minutes
                if not np.isfinite(value) or not 0 <= minutes < 60 or not 0 <= minute <= 2880:
                    raise ValueError("Invalid time or observation")
                if value >= 0:
                    visits[minute][FIELD_INDEX[variable]] = value
            if not visits:
                raise ValueError("Empty record")
            series[identifier] = visits
    if set(series) != set(labels) or set(labels.values()) != {0, 1}:
        raise ValueError(f"Observation/label mismatch in split {split}")
    return series, labels, [archive, outcomes]


def fixed_split(labels):
    fit, validate = [], []
    for target in (0, 1):
        group = sorted((key for key, value in labels.items() if value == target),
                       key=lambda key: hashlib.sha256(f"42:{key}".encode()).digest())
        boundary = max(1, len(group) // 5)
        validate.extend(group[:boundary])
        fit.extend(group[boundary:])
    if not fit or not validate:
        raise ValueError("Need disjoint nonempty development partitions")
    return sorted(fit), sorted(validate)


def normalized_sequences(train, train_ids, held):
    counts = np.zeros(len(FIELDS), dtype=np.int64)
    sums, squares = np.zeros(len(FIELDS)), np.zeros(len(FIELDS))
    for identifier in train_ids:
        for row in train[identifier].values():
            for key, value in row.items():
                counts[key] += 1
                sums[key] += value
                squares[key] += value ** 2
    means = sums / counts.clip(1)
    scales = np.sqrt(np.maximum(squares / counts.clip(1) - means ** 2, 1e-6))
    result = {}
    for identifier, visits in (train | held).items():
        minutes = sorted(visits)
        inputs = np.zeros((len(minutes), FEATURES), dtype=np.float32)
        delta = np.diff([0, *minutes]).astype(np.float32) / 60.
        for index, minute in enumerate(minutes):
            inputs[index, -1] = np.log1p(delta[index])
            for key, value in visits[minute].items():
                inputs[index, key] = np.clip((value - means[key]) / scales[key], -10., 10.)
                inputs[index, len(FIELDS) + key] = 1.
        result[identifier] = (torch.from_numpy(inputs), torch.from_numpy(delta[:, None]))
    return result


class Readout(nn.Module):
    def __init__(self, width, mixer):
        super().__init__()
        self.embed = nn.Linear(FEATURES, width)
        self.mixer = mixer
        self.head = nn.Linear(width, 1)

    def forward(self, x, dt, valid, **kwargs):
        state = self.mixer(self.embed(x), dt_scale=dt, valid_mask=valid, **kwargs)
        row = torch.arange(x.shape[0], device=x.device)
        return self.head(state[row, valid.sum(dim=1) - 1]).squeeze(-1)


def batch_data(sequences, outcomes, ids, device):
    times = [sequences[key] for key in ids]
    x, dt = (nn.utils.rnn.pad_sequence(values, batch_first=True).to(device) for values in zip(*times))
    lengths = torch.tensor([len(values) for values, _ in times], device=device)
    mask = torch.arange(x.shape[1], device=device) < lengths[:, None]
    return x, dt, mask, torch.tensor([outcomes[key] for key in ids], dtype=torch.float32, device=device)


def measurements(y, logits):
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0 or not np.isfinite(logits).all():
        raise ValueError("Invalid test labels or scores")
    roc = (rankdata(logits)[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    order = np.argsort(-logits, kind="stable")
    cutoff = np.r_[np.flatnonzero(np.diff(logits[order])), len(order) - 1]
    true_pos = np.cumsum(pos[order])[cutoff]
    ap = np.sum(np.diff(np.r_[0, true_pos]) * true_pos / (cutoff + 1)) / n_pos
    brier = np.mean((1. / (1. + np.exp(-np.clip(logits, -80., 80.))) - y) ** 2)
    return dict(auroc=float(roc), average_precision=float(ap), brier=float(brier), n=len(y), positives=n_pos)


def evaluate(args, device, build, mixer_kwargs):
    train, train_outcomes, inputs_a = records(args.data_dir, "a")
    held, held_outcomes, inputs_b = records(args.data_dir, "b")
    if set(train) & set(held):
        raise ValueError("Official train and held identifiers overlap")
    train_ids, validation_ids = fixed_split(train_outcomes)
    sequences = normalized_sequences(train, train_ids, held)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 32]))
    torch.manual_seed(args.seed)
    width = args.width
    model = Readout(width, build(args.model, width, 1).mixer).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    for step in range(args.steps):
        ids = rng.choice(train_ids, size=min(args.batch, len(train_ids)), replace=False)
        x, dt, valid, y = batch_data(sequences, train_outcomes, ids, device)
        tau = .60 - .48 * step / max(1, args.steps - 1)
        logits = model(x, dt, valid, **mixer_kwargs(model, "soft", tau))
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(logits, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    output = {}
    with torch.inference_mode():
        for label, ids, outcomes in (("validation", validation_ids, train_outcomes),
                                      ("official_b", sorted(held), held_outcomes)):
            scores = []
            targets = []
            for start in range(0, len(ids), args.batch):
                batch = ids[start:start + args.batch]
                x, dt, valid, y = batch_data(sequences, outcomes, batch, device)
                logits = model(x, dt, valid, **mixer_kwargs(model, "hard"))
                scores.extend(logits.cpu().tolist())
                targets.extend(y.cpu().tolist())
            output[label] = dict(
                measurements(np.asarray(targets), np.asarray(scores)),
                scores=scores,
                labels=targets,
                order_sha256=hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
            )
    return dict(publisher_inputs={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in inputs_a + inputs_b}, n_train=len(train_ids),
                params=sum(p.numel() for p in model.parameters()), metrics=output)
