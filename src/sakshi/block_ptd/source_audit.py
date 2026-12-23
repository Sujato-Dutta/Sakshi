"""Audit a candidate source group with noise-standardized one-step influence."""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2


class SourceAudit(NamedTuple):
    outgoing: np.ndarray
    recurrent: np.ndarray
    status: str
    rank: int
    condition: float | None
    passes: int
    outgoing_empty: bool
    recurrent_empty: bool


@lru_cache(maxsize=128)
def critical_value(size, confidence=.99):
    return float(np.sqrt(chi2.ppf(confidence, size)))


def surviving_sources(effects, *, confidence=.99):
    """Filter once and to stability, keeping the original predictors in the regression."""
    source = np.linalg.norm(effects, axis=0) > critical_value(len(effects), confidence)
    remaining = source.copy()
    passes = 1
    while remaining.any():
        updated = remaining & (np.linalg.norm(effects[remaining], axis=0) > critical_value(int(remaining.sum()), confidence))
        if np.array_equal(updated, remaining):
            break
        remaining = updated
        passes += 1
    return source, remaining, passes


def audit_sources(stimulus, response, noise, *, max_condition=1e6):
    """Compare OLS/WLS outgoing-column scores for one provisional group.

    The arrays have axes (node, probe). Known noise scales may vary by probe.
    On rank or empty-mask failures, keep the original candidate set for that arm.
    """
    x, y = (np.asarray(signal, dtype=np.float64) for signal in (stimulus, response))
    if x.ndim != 2 or x.shape != y.shape or not all(x.shape):
        raise ValueError("Use equal nonempty node-by-probe arrays")
    scale = np.broadcast_to(np.asarray(noise, dtype=np.float64), (x.shape[1],))
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(scale).all() and (scale > 0.).all()):
        raise ValueError("Probes and positive noise scales must be finite")
    design = (x / scale).T
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int((singular > singular[0] * max(design.shape) * np.finfo(x.dtype).eps).sum())
    unchanged = np.ones(len(x), dtype=bool)
    condition = float(singular[0] / singular[-1]) if singular[-1] and rank == len(x) else None
    if condition is None or condition > max_condition:
        return SourceAudit(unchanged, unchanged.copy(), "rank_or_condition", rank, condition, 0, False, False)
    q, r = np.linalg.qr(design, mode="reduced")
    dual = solve_triangular(r, q.T).T
    effects = ((y / scale) @ dual) / np.linalg.norm(dual, axis=0)
    outgoing, recurrent, passes = surviving_sources(effects)
    outgoing_empty, recurrent_empty = not outgoing.any(), not recurrent.any()
    return SourceAudit(unchanged if outgoing_empty else outgoing, unchanged if recurrent_empty else recurrent,
                       "ok", rank, condition, passes, outgoing_empty, recurrent_empty)
