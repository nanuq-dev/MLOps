"""Tests de l'optimisation des hyperparametres sur donnees synthetiques.

On verifie que l'espace de recherche est bien defini et que l'optimisation
tourne et renvoie des hyperparametres valides, sans toucher au vrai dataset.
On garde n_trials bas pour la rapidite.
"""

import numpy as np
import pandas as pd
import optuna
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

from project_6.optimization import (
    optimize_hyperparameters,
    suggest_params,
)


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
    })
    logit = -1.5 + 1.2 * X["f1"] - 0.8 * X["f2"]
    proba = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < proba).astype(int)
    return X, y


def _preprocessor_factory():
    num = SkPipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    return ColumnTransformer([("num", num, ["f1", "f2", "f3"])])


# --------------------------------------------------------------------------- #
# suggest_params
# --------------------------------------------------------------------------- #
def test_suggest_params_logreg():
    study = optuna.create_study()
    trial = study.ask()
    params = suggest_params(trial, "logreg")
    assert "C" in params


def test_suggest_params_lgbm():
    study = optuna.create_study()
    trial = study.ask()
    params = suggest_params(trial, "lgbm")
    assert "learning_rate" in params
    assert "num_leaves" in params


def test_suggest_params_rf():
    study = optuna.create_study()
    trial = study.ask()
    params = suggest_params(trial, "rf")
    assert "n_estimators" in params
    assert "max_depth" in params


def test_suggest_params_unknown_raises():
    study = optuna.create_study()
    trial = study.ask()
    with pytest.raises(ValueError):
        suggest_params(trial, "inconnu")


# --------------------------------------------------------------------------- #
# optimize_hyperparameters (integration)
# --------------------------------------------------------------------------- #
def test_optimize_returns_expected_keys(synthetic_data):
    X, y = synthetic_data
    res = optimize_hyperparameters(
        X, y, _preprocessor_factory, "logreg", "class_weight",
        n_trials=3, cv=3,
    )
    for key in ["best_params", "best_score", "study", "n_trials"]:
        assert key in res


def test_optimize_score_in_range(synthetic_data):
    X, y = synthetic_data
    res = optimize_hyperparameters(
        X, y, _preprocessor_factory, "logreg", "class_weight",
        n_trials=3, cv=3,
    )
    assert 0.0 <= res["best_score"] <= 1.0


def test_optimize_runs_all_trials(synthetic_data):
    X, y = synthetic_data
    res = optimize_hyperparameters(
        X, y, _preprocessor_factory, "logreg", "class_weight",
        n_trials=5, cv=3,
    )
    assert res["n_trials"] == 5


def test_optimize_best_params_are_valid(synthetic_data):
    """Les meilleurs params doivent etre utilisables par le modele."""
    X, y = synthetic_data
    res = optimize_hyperparameters(
        X, y, _preprocessor_factory, "logreg", "class_weight",
        n_trials=3, cv=3,
    )
    assert "C" in res["best_params"]
    assert res["best_params"]["C"] > 0
