"""Scores a lender can use: same approvals, how many bad loans and how many dollars."""
from __future__ import annotations

import numpy as np

SEED = 0  # for the bootstrap range


def approve_lowest_risk(pd_hat, approval_rate: float) -> np.ndarray:
    """Approve the lowest predicted risk until the approval rate is met. Ties keep file order."""
    if not 0 < approval_rate <= 1:
        raise ValueError("approval_rate must be above 0 and at most 1")
    pd_hat = np.asarray(pd_hat, dtype=float)
    if not np.isfinite(pd_hat).all():
        raise ValueError("predictions contain missing or infinite values")
    k = int(round(len(pd_hat) * approval_rate))
    approved = np.zeros(len(pd_hat), dtype=bool)
    approved[np.argsort(pd_hat, kind="stable")[:k]] = True
    return approved


def bad_rate(y, approved) -> float:
    return float(np.asarray(y)[approved].mean())


def loan_value(y, amount, margin: float, lgd: float) -> np.ndarray:
    """Dollars each loan makes or loses if approved."""
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    return np.where(y == 1, -lgd * amount, margin * amount)


def value_per_10k(value, approved) -> float:
    """Dollars per 10,000 applicants."""
    return float(np.asarray(value)[approved].sum() / len(approved) * 10_000)


def auc(y, pd_hat) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, pd_hat))


def paired_interval(stat_a, stat_b, n: int, draws: int = 500, seed: int = SEED) -> tuple[float, float]:
    """95% bootstrap range for stat_a - stat_b, resampling the same applicants for both."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        diffs.append(stat_a(idx) - stat_b(idx))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)
