import json
from datetime import datetime

import numpy as np
import pytest
import sklearn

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


def test_duplicate_names_are_refused():
    with pytest.raises(ValueError):
        model("logistic")(lambda: None)


def test_cli(capsys):
    assert main(["leaderboard", "run", "--model", "logistic", "--draws", "10", "--json"]) == 0
    assert {r["model"] for r in json.loads(capsys.readouterr().out)} == {"logistic", "one-score-cutoff"}
    assert main(["leaderboard", "run", "--dataset", "nope"]) == 1
    assert "unknown dataset" in capsys.readouterr().err


def test_out_saves_the_run_and_does_not_overwrite(tmp_path, capsys):
    out = tmp_path / "results.json"
    command = ["leaderboard", "run", "--model", "logistic", "--draws", "10", "--json", "--out", str(out)]
    assert main(command) == 0
    saved = json.loads(out.read_text())
    assert saved["rows"] == json.loads(capsys.readouterr().out)
    assert saved["seed"] == 0 and saved["draws"] == 10
    assert datetime.fromisoformat(saved["date"]).tzinfo is not None
    assert saved["versions"]["scikit-learn"] == sklearn.__version__

    out.write_text("keep me")
    assert main(command) == 1
    assert "--force" in capsys.readouterr().err
    assert out.read_text() == "keep me"
    assert main([*command, "--force"]) == 0
    assert json.loads(out.read_text())["rows"] == saved["rows"]


def test_out_in_a_missing_folder(tmp_path, capsys):
    assert main(["leaderboard", "run", "--out", str(tmp_path / "missing" / "results.json")]) == 1
    assert "does not exist" in capsys.readouterr().err
