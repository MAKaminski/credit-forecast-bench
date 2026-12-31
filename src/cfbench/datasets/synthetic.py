"""Simulated installment loans. Runs offline and every outcome is known."""
import numpy as np
import pandas as pd

from ..registry import Dataset, dataset


@dataset("synthetic-installment")
def synthetic_installment(n: int = 20_000, seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    period = np.sort(rng.integers(0, 24, n))
    score = np.clip(rng.normal(680, 60, n), 450, 850)
    dti = np.clip(rng.gamma(4, 0.08, n), 0, 1.2)
    utilization = np.clip(rng.beta(2, 3, n), 0, 1)
    inquiries = rng.poisson(1.5, n)
    months_on_job = rng.exponential(48, n)
    amount = np.round(np.exp(rng.normal(9.0, 0.5, n)), -2)

    log_odds = (
        -2.9
        - 0.011 * (score - 680)
        + 1.6 * (dti - 0.32)
        + 2.2 * np.maximum(utilization - 0.6, 0) * 2
        + 0.16 * (inquiries - 1.5)
        - 0.004 * (np.minimum(months_on_job, 120) - 40)
        + 0.015 * (period - 12)
    )
    y = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    X = pd.DataFrame(
        {
            "score": score,
            "dti": dti,
            "utilization": utilization,
            "inquiries": inquiries,
            "months_on_job": months_on_job,
        }
    )
    return Dataset(
        name="synthetic-installment",
        X=X,
        y=pd.Series(y.astype(int)),
        amount=pd.Series(amount),
        period=pd.Series(period),
        margin=0.12,
        lgd=0.65,
        source="Simulated in this repo",
        license="Apache-2.0",
        direction={"score": -1, "dti": 1, "utilization": 1, "inquiries": 1, "months_on_job": -1},
    )
