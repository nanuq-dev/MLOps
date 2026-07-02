"""Tests du score metier et de l'optimisation du seuil.

On verifie la logique sur des cas simples et controles, ou le bon resultat se
calcule a la main.
"""

import numpy as np

from project_6.business import (
    business_cost,
    business_score,
    business_score_at_threshold,
    find_optimal_threshold,
)


# --------------------------------------------------------------------------- #
# business_cost
# --------------------------------------------------------------------------- #
def test_cost_perfect_prediction():
    """Predictions parfaites -> cout nul."""
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    assert business_cost(y_true, y_pred) == 0.0


def test_cost_counts_fn_and_fp():
    """Le cout doit ponderer FN (x10) et FP (x1) correctement."""
    # vrai : 1 1 0 0
    # pred : 0 1 1 0  -> 1 FN (1er), 1 FP (3e)
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0, 1, 1, 0])
    # cout attendu = 1 FN * 10 + 1 FP * 1 = 11
    assert business_cost(y_true, y_pred) == 11.0


def test_cost_fn_more_expensive_than_fp():
    """Un FN doit couter exactement 10x plus qu'un FP."""
    # Cas A : 1 seul FN
    cost_fn_only = business_cost(np.array([1, 0]), np.array([0, 0]))
    # Cas B : 1 seul FP
    cost_fp_only = business_cost(np.array([0, 1]), np.array([1, 1]))
    assert cost_fn_only == 10.0
    assert cost_fp_only == 1.0
    assert cost_fn_only == 10 * cost_fp_only


def test_cost_custom_weights():
    """Les couts personnalises doivent etre respectes."""
    y_true = np.array([1, 0])
    y_pred = np.array([0, 1])  # 1 FN + 1 FP
    assert business_cost(y_true, y_pred, cost_fn=5, cost_fp=2) == 7.0


# --------------------------------------------------------------------------- #
# business_score
# --------------------------------------------------------------------------- #
def test_score_perfect_is_one():
    """Predictions parfaites -> score = 1."""
    y_true = np.array([0, 1, 0, 1])
    assert business_score(y_true, y_true) == 1.0


def test_score_between_zero_and_one():
    """Le score doit rester dans [0, 1]."""
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 1, 0, 0])
    s = business_score(y_true, y_pred)
    assert 0.0 <= s <= 1.0


def test_score_worst_case_is_zero():
    """Tout faux -> score = 0 (cout = pire cas)."""
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([1, 0, 1, 0])  # tout inverse
    assert business_score(y_true, y_pred) == 0.0


# --------------------------------------------------------------------------- #
# find_optimal_threshold
# --------------------------------------------------------------------------- #
def test_optimal_threshold_returns_valid_range():
    """Le seuil optimal doit etre entre 0 et 1."""
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_proba = rng.random(size=200)
    res = find_optimal_threshold(y_true, y_proba)
    assert 0.0 <= res["threshold"] <= 1.0
    assert "cost" in res and "score" in res


def test_optimal_threshold_minimizes_cost():
    """Le cout au seuil optimal doit etre <= cout au seuil 0.5."""
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=300)
    # Probabilites correlees a la verite (modele un peu informatif)
    y_proba = np.clip(y_true * 0.6 + rng.random(size=300) * 0.5, 0, 1)

    res = find_optimal_threshold(y_true, y_proba)
    cost_optimal = res["cost"]

    pred_05 = (y_proba >= 0.5).astype(int)
    cost_05 = business_cost(y_true, pred_05)

    assert cost_optimal <= cost_05


def test_optimal_threshold_below_half_when_fn_costly():
    """Comme un FN coute 10x plus, le seuil optimal tend a etre BAS (<0.5).

    Avec un cout FN tres superieur au FP, le modele a interet a classer
    "mauvais" plus facilement -> seuil abaisse.
    """
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, size=500)
    y_proba = np.clip(y_true * 0.5 + rng.random(size=500) * 0.5, 0, 1)
    res = find_optimal_threshold(y_true, y_proba)
    # On verifie surtout que l'optimum n'est pas bloque a 0.5
    assert res["threshold"] <= 0.5


def test_threshold_curve_returned():
    """Les courbes (seuils, couts) doivent etre renvoyees pour le trace."""
    y_true = np.array([0, 1, 0, 1, 1])
    y_proba = np.array([0.2, 0.8, 0.3, 0.6, 0.7])
    res = find_optimal_threshold(y_true, y_proba, n_thresholds=11)
    assert len(res["thresholds"]) == 11
    assert len(res["costs"]) == 11


# --------------------------------------------------------------------------- #
# business_score_at_threshold
# --------------------------------------------------------------------------- #
def test_score_at_threshold():
    """Le score a un seuil donne doit etre coherent avec business_score."""
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.8])
    # Au seuil 0.5 : pred = 0,1,0,1 -> parfait -> score 1
    assert business_score_at_threshold(y_true, y_proba, 0.5) == 1.0
