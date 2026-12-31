import json
from dataclasses import replace

import numpy as np
import pytest

from cfbench.cli import main
from cfbench.metrics import approve_lowest_risk, bad_rate, loan_value, value_per_10k
from cfbench.registry import DATASETS, MODELS, model
from cfbench.run import run, time_split


def test_approves_lowest_risk_first():
    assert approve_lowest_risk([0.9, 0.1, 0.5, 0.2], 0.5).tolist() == [False, True, False, True]


def test_rejects_missing_predictions():
    with pytest.raises(ValueError):
        approve_lowest_risk([0.1, np.nan], 0.5)


def test_dollars_by_hand():
    value = loan_value([0, 1], [1000, 1000], margin=0.1, lgd=0.6)
    assert value.tolist() == [100, -600]
    assert value_per_10k(value, np.array([True, True])) == pytest.approx(-2_500_000)
    assert bad_rate([0, 1], np.array([True, True])) == 0.5


def test_no_period_on_both_sides():
    period = np.repeat(np.arange(10), 5)
    train, test = time_split(period)
    assert not set(period[train]) & set(period[test])
    assert period[train].max() < period[test].min()
    assert (train ^ test).all()


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_every_dataset_loads(name):
    data = DATASETS[name]()
    assert data.source and data.license
    assert 0 < data.y.mean() < 1


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_returns_probabilities(name):
    data = DATASETS["synthetic-installment"]()
    X, y = data.X[:3000], data.y[:3000]
    p = MODELS[name]().fit(X, y).predict_pd(X)
    assert len(p) == len(X) and (p >= 0).all() and (p <= 1).all()


def test_same_approvals_for_every_model_and_repeatable():
    a = run("synthetic-installment", draws=20)
    assert {r["approval_rate"] for r in a} == {0.4}
    assert a == run("synthetic-installment", draws=20)


def largest_step_against(fitted, data, feature):
    """The most that predicted risk moves the wrong way as one feature rises and the others stay fixed."""
    applicants = data.X[::400]
    grid = np.linspace(data.X[feature].min(), data.X[feature].max(), 50)
    risk = np.array([fitted.predict_pd(applicants.assign(**{feature: value})) for value in grid])
    return (-data.direction[feature] * np.diff(risk, axis=0)).max()


def test_monotone_risk_follows_every_declared_direction():
    data = DATASETS["synthetic-installment"]()
    monotone = MODELS["gradient-boosting-monotone"]()
    monotone.set_direction(data.direction)
    monotone.fit(data.X, data.y)
    assert data.direction["score"] == -1
    assert all(largest_step_against(monotone, data, feature) <= 1e-12 for feature in data.direction)
    # Without the constraints, risk does rise with the score for some applicants.
    assert largest_step_against(MODELS["gradient-boosting"]().fit(data.X, data.y), data, "score") > 1e-3


def test_run_gives_the_model_the_directions(monkeypatch):
    data = DATASETS["synthetic-installment"]()
    monkeypatch.setitem(DATASETS, "no-directions", lambda: replace(data, direction={}))
    names = ["gradient-boosting", "gradient-boosting-monotone"]

    def auc_by_model(dataset):
        return {r["model"]: r["auc"] for r in run(dataset, names, draws=1)}

    plain, constrained = auc_by_model("no-directions"), auc_by_model("synthetic-installment")
    assert plain[names[0]] == plain[names[1]] == constrained[names[0]] != constrained[names[1]]


@pytest.mark.parametrize("direction", [{"income": 1}, {"score": 0}])
def test_a_wrong_direction_is_refused(direction):
    with pytest.raises(ValueError, match="direction"):
        replace(DATASETS["synthetic-installment"](), direction=direction)


def test_duplicate_names_are_refused():
    with pytest.raises(ValueError):
        model("logistic")(lambda: None)


def test_cli(capsys):
    assert main(["leaderboard", "run", "--model", "logistic", "--draws", "10", "--json"]) == 0
    assert {r["model"] for r in json.loads(capsys.readouterr().out)} == {"logistic", "one-score-cutoff"}
    assert main(["leaderboard", "run", "--dataset", "nope"]) == 1
    assert "unknown dataset" in capsys.readouterr().err
