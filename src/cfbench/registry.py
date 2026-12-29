"""One registry for datasets and one for models. Adding either is one decorated function."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import pandas as pd


@dataclass(frozen=True)
class Dataset:
    """Loans with known outcomes.

    X       features known when the decision was made
    y       1 = the loan went bad, 0 = it paid
    amount  dollars lent
    period  integer time order; the benchmark trains on early periods and tests on late ones
    margin  dollars earned per dollar lent when a loan pays
    lgd     share of the amount lost when a loan goes bad
    """

    name: str
    X: pd.DataFrame
    y: pd.Series
    amount: pd.Series
    period: pd.Series
    margin: float
    lgd: float
    source: str
    license: str

    def __post_init__(self) -> None:
        n = len(self.X)
        if not n == len(self.y) == len(self.amount) == len(self.period):
            raise ValueError(f"{self.name}: X, y, amount and period need the same length")
        if not set(self.y.unique()) <= {0, 1}:
            raise ValueError(f"{self.name}: y must be 0 or 1")
        if self.period.nunique() < 2:
            raise ValueError(f"{self.name}: at least two periods are needed for a time split")


class Model(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Model": ...

    def predict_pd(self, X: pd.DataFrame): ...


DATASETS: dict[str, Callable[[], Dataset]] = {}
MODELS: dict[str, Callable[[], Model]] = {}


def _register(table: dict, name: str):
    def wrap(factory):
        if name in table:
            raise ValueError(f"'{name}' is already registered")
        table[name] = factory
        return factory

    return wrap


def dataset(name: str):
    return _register(DATASETS, name)


def model(name: str):
    return _register(MODELS, name)
