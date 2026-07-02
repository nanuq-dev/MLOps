"""Tests du wrapper de serving avec seuil metier.

On verifie le comportement du wrapper sur un petit modele entraine, et le
cycle complet log -> reload via MLflow (sur un tracking temporaire).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from project_6.serving import ThresholdModel, predict_decision


@pytest.fixture
def fitted_model_and_data():
    """Entraine une regression logistique simple sur donnees synthetiques."""
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    y = (X["f1"] + rng.normal(scale=0.3, size=n) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return model, X


# --------------------------------------------------------------------------- #
# Comportement du wrapper
# --------------------------------------------------------------------------- #
def test_wrapper_returns_proba_and_decision(fitted_model_and_data):
    model, X = fitted_model_and_data
    wrapper = ThresholdModel(model, threshold=0.5)
    out = predict_decision(wrapper, X)
    assert "probability" in out.columns
    assert "decision" in out.columns
    assert len(out) == len(X)


def test_wrapper_decision_respects_threshold(fitted_model_and_data):
    """La decision doit etre 1 ssi la probabilite depasse le seuil."""
    model, X = fitted_model_and_data
    wrapper = ThresholdModel(model, threshold=0.5)
    out = predict_decision(wrapper, X)
    expected = (out["probability"] >= 0.5).astype(int)
    assert (out["decision"] == expected).all()


def test_lower_threshold_gives_more_positive_decisions(fitted_model_and_data):
    """Un seuil plus bas doit classer PLUS de clients en defaut (decision=1).

    C'est la logique metier : seuil bas = plus prudent = plus de refus.
    """
    model, X = fitted_model_and_data
    out_low = predict_decision(ThresholdModel(model, 0.2), X)
    out_high = predict_decision(ThresholdModel(model, 0.8), X)
    assert out_low["decision"].sum() >= out_high["decision"].sum()


def test_threshold_stored_as_float(fitted_model_and_data):
    model, _ = fitted_model_and_data
    wrapper = ThresholdModel(model, threshold=0.37)
    assert isinstance(wrapper.threshold, float)
    assert wrapper.threshold == 0.37


# --------------------------------------------------------------------------- #
# Cycle MLflow log -> reload (integration)
# --------------------------------------------------------------------------- #
def test_log_and_reload_roundtrip(fitted_model_and_data, tmp_path):
    """Le modele emballe doit se logger puis se recharger et predire pareil."""
    import mlflow
    from project_6.serving import log_threshold_model

    model, X = fitted_model_and_data
    threshold = 0.4

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    mlflow.set_experiment("test_serving")

    with mlflow.start_run():
        info = log_threshold_model(
            model, threshold, artifact_path="model", input_example=X.head()
        )

    # Rechargement et prediction
    loaded = mlflow.pyfunc.load_model(info.model_uri)
    preds = loaded.predict(X.head())

    assert "probability" in preds.columns
    assert "decision" in preds.columns
    # Les decisions rechargees doivent respecter le seuil
    expected = (preds["probability"] >= threshold).astype(int)
    assert (preds["decision"] == expected).all()
