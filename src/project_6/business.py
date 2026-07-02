"""Score metier et optimisation du seuil de decision (specifique a la mission).

Contexte metier (consigne de Michael) :
- Un FAUX NEGATIF (FN) = un mauvais client predit bon = credit accorde a tort
  -> perte en capital. C'est l'erreur la plus couteuse.
- Un FAUX POSITIF (FP) = un bon client predit mauvais = credit refuse a tort
  -> manque a gagner en marge. Erreur moins grave.
- Hypothese de travail : cout(FN) = 10 x cout(FP).

Deux idees cles implementees ici :

1. UN SCORE METIER : on ne juge pas un modele sur l'accuracy (trompeuse en cas
   de desequilibre) mais sur le COUT TOTAL de ses erreurs, pondere par la gravite.

2. UN SEUIL OPTIMAL : un modele predit une PROBABILITE. Pour decider "bon" ou
   "mauvais", on compare cette probabilite a un SEUIL. Le seuil par defaut (0.5)
   n'est PAS optimal quand les couts sont asymetriques : comme un FN coute 10x
   plus cher, on a interet a etre plus prudent et a baisser le seuil (classer
   "mauvais" plus facilement). On cherche donc le seuil qui MINIMISE le cout total.

Ces fonctions sont destinees a etre remontees dans nanuq apres validation.
"""

from __future__ import annotations

import numpy as np

# Couts metier par defaut (consigne : FN coute 10x plus qu'un FP)
COST_FN = 10.0
COST_FP = 1.0


def business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> float:
    """Calcule le cout metier total d'un ensemble de predictions.

    cout = (nombre de FN) x cost_fn + (nombre de FP) x cost_fp

    Parameters
    ----------
    y_true : vraies classes (0 = bon, 1 = mauvais).
    y_pred : classes predites (0/1).
    cost_fn : cout d'un faux negatif (defaut 10).
    cost_fp : cout d'un faux positif (defaut 1).

    Returns
    -------
    Cout total (float). Plus il est BAS, mieux c'est.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Faux negatif : vrai = 1 (mauvais) mais predit = 0 (bon)
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    # Faux positif : vrai = 0 (bon) mais predit = 1 (mauvais)
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))

    return fn * cost_fn + fp * cost_fp


def business_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> float:
    """Score metier NORMALISE entre 0 et 1 (1 = parfait, 0 = pire cas).

    Le cout brut depend du nombre de clients : difficile a comparer entre jeux
    de tailles differentes. On le normalise en le divisant par le PIRE cout
    possible (celui ou on se trompe sur absolument tout), puis on inverse pour
    obtenir un score ou PLUS HAUT = MIEUX (plus intuitif pour comparer/optimiser).

    score = 1 - (cout_obtenu / cout_pire_cas)
    """
    y_true = np.asarray(y_true)

    cost = business_cost(y_true, y_pred, cost_fn, cost_fp)

    # Pire cas : tous les positifs raters (FN) + tous les negatifs en FP
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    worst_cost = n_pos * cost_fn + n_neg * cost_fp

    if worst_cost == 0:
        return 1.0  # cas degenere : aucun echantillon
    return 1.0 - (cost / worst_cost)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
    n_thresholds: int = 101,
) -> dict[str, float | np.ndarray]:
    """Cherche le seuil de decision qui MINIMISE le cout metier.

    On balaie des seuils de 0 a 1. Pour chacun, on transforme les probabilites
    en classes (proba >= seuil -> 1) et on calcule le cout metier. On retient le
    seuil de cout minimal.

    Parameters
    ----------
    y_true : vraies classes.
    y_proba : probabilites predites pour la classe 1 (entre 0 et 1).
    cost_fn, cost_fp : couts metier.
    n_thresholds : nombre de seuils testes entre 0 et 1.

    Returns
    -------
    dict avec :
      - "threshold" : le seuil optimal trouve ;
      - "cost" : le cout metier a ce seuil ;
      - "score" : le score metier normalise a ce seuil ;
      - "thresholds" : tous les seuils testes (pour tracer la courbe) ;
      - "costs" : le cout a chaque seuil (pour tracer la courbe).
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    costs = np.array([
        business_cost(y_true, (y_proba >= t).astype(int), cost_fn, cost_fp)
        for t in thresholds
    ])

    best_idx = int(np.argmin(costs))
    best_threshold = float(thresholds[best_idx])
    best_cost = float(costs[best_idx])

    best_pred = (y_proba >= best_threshold).astype(int)
    best_score = business_score(y_true, best_pred, cost_fn, cost_fp)

    return {
        "threshold": best_threshold,
        "cost": best_cost,
        "score": best_score,
        "thresholds": thresholds,
        "costs": costs,
    }


def business_score_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> float:
    """Raccourci : score metier pour un seuil donne, a partir des probabilites."""
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return business_score(y_true, y_pred, cost_fn, cost_fp)
