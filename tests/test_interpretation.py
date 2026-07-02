"""Tests de l'interpretabilite SHAP sur un modele d'arbres reel (petit).

On entraine un LightGBM sur donnees synthetiques, calcule les valeurs SHAP,
et verifie l'importance globale et l'explication locale.
"""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from project_6.interpretation import (
    compute_shap_values,
    global_feature_importance,
    local_explanation,
)


@pytest.fixture
def fitted_tree_model():
    """LightGBM entraine sur donnees synthetiques (features preprocessees)."""
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
        "f4": rng.normal(size=n),
    })
    # f1 et f2 influentes, f3/f4 bruit
    logit = 1.5 * X["f1"] - 1.0 * X["f2"]
    proba = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < proba).astype(int)
    model = LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
    return model, X


# --------------------------------------------------------------------------- #
# compute_shap_values
# --------------------------------------------------------------------------- #
def test_shap_values_shape(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=100)
    # Une valeur SHAP par (echantillon, feature)
    assert res["shap_values"].shape == (100, X.shape[1])


def test_shap_sampling_respected(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=50)
    assert len(res["X_sample"]) == 50


def test_shap_no_sampling_when_small(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=1000)
    # X a 300 lignes < 1000 -> pas d'echantillonnage
    assert len(res["X_sample"]) == 300


# --------------------------------------------------------------------------- #
# global_feature_importance
# --------------------------------------------------------------------------- #
def test_global_importance_ranking(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=200)
    imp = global_feature_importance(res["shap_values"], list(X.columns), top_n=4)

    assert list(imp.columns) == ["feature", "importance"]
    assert len(imp) == 4
    # Les features influentes (f1, f2) doivent dominer f3/f4
    top2 = set(imp.head(2)["feature"])
    assert "f1" in top2 or "f2" in top2


def test_global_importance_sorted(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=200)
    imp = global_feature_importance(res["shap_values"], list(X.columns))
    # Importances decroissantes
    vals = imp["importance"].values
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))


# --------------------------------------------------------------------------- #
# local_explanation
# --------------------------------------------------------------------------- #
def test_local_explanation_structure(fitted_tree_model):
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=100)
    exp = local_explanation(
        res["shap_values"], res["X_sample"], client_index=0,
        base_value=res["base_value"], top_n=3,
    )
    assert "contributions" in exp
    assert "prediction" in exp
    assert len(exp["contributions"]) == 3
    assert list(exp["contributions"].columns) == ["feature", "valeur_client", "contribution"]


def test_local_prediction_consistency(fitted_tree_model):
    """La prediction = base_value + somme de TOUTES les contributions SHAP."""
    model, X = fitted_tree_model
    res = compute_shap_values(model, X, max_samples=100)
    client_idx = 5
    # Somme complete des contributions du client
    full_sum = res["shap_values"][client_idx].sum()
    expected = float(res["base_value"]) + float(full_sum)

    exp = local_explanation(
        res["shap_values"], res["X_sample"], client_index=client_idx,
        base_value=res["base_value"],
    )
    assert exp["prediction"] == pytest.approx(expected, abs=1e-6)
