"""Frozen numerical Stage 1 gates for a later, separately authorized qualification."""
from itertools import combinations
from math import ceil, isfinite
from statistics import mean


BACKBONES = ("transformer", "looped", "gru")
DOMAINS = ("ada", "clrs", "minigrid", "clutrr")
SEEDS = tuple(range(24101, 24109))
PREFIXES = (0, 32, 64, 128, 256, 512)


def transfer_area(scores):
    if len(scores) != len(PREFIXES):
        raise ValueError("Missing CLUTRR accuracy checkpoint")
    return sum((right - left) * (a + b) / 2
               for left, right, a, b in zip(PREFIXES, PREFIXES[1:], scores, scores[1:])) / PREFIXES[-1]


def paired_bound(differences):
    """Invert the one-sided exact sign-flip test with seven-way correction."""
    values = tuple(differences)
    if len(values) != len(SEEDS) or not all(map(isfinite, values)):
        raise ValueError("Incomplete paired inference inputs")
    # At null shift h, each nonempty flipped subset contributes to the tail
    # exactly when its mean is <= h. The empty subset contributes one tie.
    thresholds = sorted(mean(group) for k in range(1, len(values) + 1) for group in combinations(values, k))
    first_nonrejection = ceil((.05 / 7) * 2 ** len(values)) - 1
    return thresholds[first_nonrejection - 1]


def decision(scores, curves, governance, a100_hours):
    required = ("full", "observation_only") + BACKBONES
    if any(set(scores[arm]) != set(SEEDS) for arm in required):
        raise ValueError("Qualification requires all eight paired seed results")
    performance = {arm: {s: mean(scores[arm][s][name] for name in DOMAINS) for s in SEEDS}
                   for arm in required}
    transfer = {arm: {s: transfer_area(curves[arm][s]) for s in SEEDS} for arm in ("full",) + BACKBONES}
    strongest = max(BACKBONES, key=lambda arm: mean(performance[arm].values()))
    best_transfer = max(BACKBONES, key=lambda arm: mean(transfer[arm].values()))
    per_domain = {domain: mean(scores["full"][s][domain] - scores[strongest][s][domain] for s in SEEDS)
                  for domain in DOMAINS}
    pairs = {}
    for tag, matrix, controls in (("performance", performance, BACKBONES + ("observation_only",)),
                                  ("transfer", transfer, BACKBONES)):
        for arm in controls:
            delta = [matrix["full"][s] - matrix[arm][s] for s in SEEDS]
            pairs[f"{tag}/{arm}"] = {"difference": mean(delta), "lower": paired_bound(delta), "by_seed": delta}
    primary = pairs[f"performance/{strongest}"]
    transfer_test = pairs[f"transfer/{best_transfer}"]
    revision = pairs["performance/observation_only"]
    denominator = mean(transfer[best_transfer].values())
    relative = transfer_test["difference"] / denominator if denominator > 0 else None
    gates = {"mean_advantage": primary["difference"] >= .05,
             "individual_wins": sum(value > 0 for value in per_domain.values()) >= 3,
             "maximum_regression": min(per_domain.values()) >= -.03,
             "transfer_efficiency": relative is not None and relative >= .10,
             "revision_contribution": revision["difference"] >= .02,
             "corrected_bounds": min(primary["lower"], transfer_test["lower"], revision["lower"]) > 0,
             "certifiable_execution": governance["certifiable_execution"] >= .90,
             "historical_retention": governance["historical_retention"] >= .99,
             "unaffected_retention": governance["unaffected_retention"] >= .99,
             "deployed_contract": governance["violations"] == 0 and governance["fixtures_pass"],
             "a100_allocation": a100_hours <= 20}
    status = "INCOMPLETE" if relative is None else ("PASS" if all(gates.values()) else "FAIL")
    return {"decision": status, "gates": gates, "pairs": pairs, "per_domain_delta": per_domain,
            "strongest_backbone": strongest, "strongest_transfer": best_transfer, "relative_transfer": relative}
