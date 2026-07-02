"""Tests du module de modelisation sur donnees synthetiques.

On verifie que les pipelines se construisent et que l'evaluation par CV
retourne des metriques coherentes, sans toucher au vrai dataset.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

from project_6.modeling import (
    build_model_pipeline,
    evaluate_model_cv,
    make_classifier,
)


@pytest.fixture
def synthetic_data():
    """Petit jeu synthetique desequilibre (~15% de positifs)."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "f3": rng.normal(size=n),
    })
    logit = -2.0 + 1.2 * X["f1"] - 0.8 * X["f2"]
    proba = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < proba).astype(int)
    return X, y


def _preprocessor_factory():
    """Fabrique un preprocessing numerique neuf a chaque appel."""
    num = SkPipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    return ColumnTransformer([("num", num, ["f1", "f2", "f3"])])


# --------------------------------------------------------------------------- #
# make_classifier
# --------------------------------------------------------------------------- #
def test_make_classifier_class_weight():
    """En strategie class_weight, le modele doit etre pondere."""
    clf = make_classifier("logreg", "class_weight")
    assert clf.class_weight == "balanced"


def test_make_classifier_smote_no_weight():
    """En strategie SMOTE, le modele ne doit PAS etre pondere."""
    clf = make_classifier("logreg", "smote")
    assert clf.class_weight is None


def test_make_classifier_unknown_raises():
    with pytest.raises(ValueError):
        make_classifier("inconnu", "class_weight")


# --------------------------------------------------------------------------- #
# build_model_pipeline
# --------------------------------------------------------------------------- #
def test_pipeline_without_smote():
    """Sans SMOTE, le pipeline ne doit pas contenir d'etape smote."""
    clf = make_classifier("logreg", "class_weight")
    pipe = build_model_pipeline(_preprocessor_factory(), clf, use_smote=False)
    assert "smote" not in pipe.named_steps


def test_pipeline_with_smote():
    """Avec SMOTE, l'etape smote doit etre presente."""
    clf = make_classifier("logreg", "smote")
    pipe = build_model_pipeline(_preprocessor_factory(), clf, use_smote=True)
    assert "smote" in pipe.named_steps


# --------------------------------------------------------------------------- #
# evaluate_model_cv (integration)
# --------------------------------------------------------------------------- #
def test_evaluate_returns_expected_keys(synthetic_data):
    X, y = synthetic_data
    res = evaluate_model_cv(
        X, y, _preprocessor_factory, "logreg", "class_weight", cv=3
    )
    for key in ["business_score_mean", "auc_mean", "accuracy_mean", "threshold_mean"]:
        assert key in res


def test_evaluate_metrics_in_valid_range(synthetic_data):
    X, y = synthetic_data
    res = evaluate_model_cv(
        X, y, _preprocessor_factory, "logreg", "class_weight", cv=3
    )
    assert 0.0 <= res["business_score_mean"] <= 1.0
    assert 0.0 <= res["auc_mean"] <= 1.0
    assert 0.0 <= res["accuracy_mean"] <= 1.0
    assert 0.0 <= res["threshold_mean"] <= 1.0


def test_evaluate_smote_runs(synthetic_data):
    """L'evaluation avec SMOTE doit s'executer sans erreur."""
    X, y = synthetic_data
    res = evaluate_model_cv(
        X, y, _preprocessor_factory, "logreg", "smote", cv=3
    )
    assert res["strategy"] == "smote"
    assert len(res["business_scores_per_fold"]) == 3
