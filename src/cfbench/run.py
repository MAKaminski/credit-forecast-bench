"""Train on early loans, test on later ones, score every model the same way."""
from __future__ import annotations

import numpy as np

from . import datasets, models  # noqa: F401  (fills the registries)
from .metrics import approve_lowest_risk, auc, bad_rate, loan_value, paired_interval, value_per_10k
from .registry import DATASETS, MODELS

BASELINE = "one-score-cutoff"


def time_split(period, test_share: float = 0.3):
    """Whole periods go to one side or the other, so no month is in both."""
    period = np.asarray(period)
    values = np.unique(period)
    first_test = values[max(1, int(np.floor(len(values) * (1 - test_share))))]
    return period < first_test, period >= first_test


def run(dataset_name: str, model_names=None, approval_rate: float = 0.4, draws: int = 500) -> list[dict]:
    data = DATASETS[dataset_name]()
    names = list(model_names or MODELS)
    if BASELINE not in names:
        names.insert(0, BASELINE)
    train, test = time_split(data.period)
    y = data.y[test].to_numpy()
    value = loan_value(y, data.amount[test], data.margin, data.lgd)

    preds = {}
    for name in names:
        candidate = MODELS[name]()
        if hasattr(candidate, "set_direction"):
            candidate.set_direction(data.direction)
        fitted = candidate.fit(data.X[train], data.y[train])
        preds[name] = np.asarray(fitted.predict_pd(data.X[test]), dtype=float)

    def dollars(name):
        def stat(idx):
            return value_per_10k(value[idx], approve_lowest_risk(preds[name][idx], approval_rate))

        return stat

    everyone = np.arange(len(y))
    rows = []
    for name in names:
        approved = approve_lowest_risk(preds[name], approval_rate)
        row = {
            "dataset": dataset_name,
            "model": name,
            "approval_rate": approval_rate,
            "bad_rate": bad_rate(y, approved),
            "value_per_10k": value_per_10k(value, approved),
            "auc": auc(y, preds[name]),
            "gain_per_10k": 0.0,
            "gain_low": 0.0,
            "gain_high": 0.0,
        }
        if name != BASELINE:
            row["gain_per_10k"] = dollars(name)(everyone) - dollars(BASELINE)(everyone)
            row["gain_low"], row["gain_high"] = paired_interval(
                dollars(name), dollars(BASELINE), len(y), draws
            )
        rows.append(row)
    return sorted(rows, key=lambda r: -r["value_per_10k"])


def _money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def to_markdown(rows: list[dict]) -> str:
    out = [
        "| Model | Bad rate | Value per 10,000 applicants | Gain over one-score cutoff (95% range) | AUC |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        gain = (
            "baseline"
            if r["model"] == BASELINE
            else f"{_money(r['gain_per_10k'])} ({_money(r['gain_low'])} to {_money(r['gain_high'])})"
        )
        out.append(f"| {r['model']} | {r['bad_rate']:.2%} | {_money(r['value_per_10k'])} | {gain} | {r['auc']:.3f} |")
    return "\n".join(out)
