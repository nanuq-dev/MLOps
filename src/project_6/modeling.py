"""Modelisation : construction des pipelines et evaluation par CV stratifiee.

Ce module orchestre l'entrainement et la comparaison des modeles selon les
exigences de la mission :
- validation croisee STRATIFIEE (conserve le taux de defaut dans chaque pli) ;
- gestion du desequilibre par class_weight OU SMOTE ;
- preprocessing insere DANS la CV (pas de fuite) ;
- evaluation sur le SCORE METIER au seuil optimal, avec AUC/accuracy en controle.

Point technique important sur SMOTE : il ne doit etre applique que sur le train
de chaque pli, jamais sur la validation. C'est pourquoi on utilise le Pipeline
d'imbalanced-learn (et non celui de sklearn) : il n'applique le reechantillonnage
qu'a l'entrainement, automatiquement.

Ces fonctions sont concues pour etre remontees dans nanuq apres validation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from project_6.business import find_optimal_threshold

# LightGBM est importe paresseusement pour ne pas le rendre obligatoire au chargement
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def make_classifier(name: str, strategy: str, random_state: int = 42) -> Any:
    """Instancie un classifieur avec la strategie de desequilibre demandee.

    Parameters
    ----------
    name : "logreg", "rf" ou "lgbm".
    strategy : "class_weight" (pondere les classes) ou "smote" (pas de ponderation
               ici, le reechantillonnage est gere par le pipeline).
    """
    # En strategie class_weight, on pondere ; en SMOTE, le modele reste neutre
    # (le reequilibrage vient du sur-echantillonnage en amont).
    cw = "balanced" if strategy == "class_weight" else None

    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, class_weight=cw, n_jobs=-1, random_state=random_state
        )
    if name == "lgbm":
        if not HAS_LGBM:
            raise ImportError("lightgbm n'est pas installe")
        return LGBMClassifier(
            n_estimators=300, class_weight=cw, random_state=random_state, verbose=-1
        )
    raise ValueError(f"Modele inconnu : {name}")


def build_model_pipeline(
    preprocessor: Any,
    classifier: Any,
    use_smote: bool,
    random_state: int = 42,
) -> ImbPipeline:
    """Assemble preprocessing + (SMOTE optionnel) + classifieur.

    On utilise TOUJOURS le Pipeline d'imbalanced-learn (meme sans SMOTE) pour
    une interface homogene. Sans SMOTE, il se comporte comme un pipeline sklearn
    normal.
    """
    steps = [("preprocessor", preprocessor)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("classifier", classifier))
    return ImbPipeline(steps)


def evaluate_model_cv(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    preprocessor_factory: Any,
    model_name: str,
    strategy: str,
    cv: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evalue un modele par validation croisee stratifiee sur le score metier.

    Pour chaque pli :
      1. on (re)construit un preprocessing neuf (apprentissage sur le train du pli) ;
      2. on entraine le pipeline (avec SMOTE si demande) sur le train ;
      3. on predit les probabilites sur la validation ;
      4. on cherche le seuil optimal (cout metier minimal) sur ce pli ;
      5. on mesure score metier, AUC et accuracy.

    Parameters
    ----------
    X : features (DataFrame).
    y : cible.
    preprocessor_factory : fonction SANS argument qui retourne un preprocessing
        neuf a chaque appel (indispensable : un meme objet ne doit pas etre
        reutilise entre plis, sinon fuite).
    model_name : "logreg", "rf", "lgbm".
    strategy : "class_weight" ou "smote".
    cv : nombre de plis.

    Returns
    -------
    dict avec les moyennes et ecarts-types des metriques sur les plis, plus le
    detail par pli.
    """
    y = np.asarray(y)
    use_smote = strategy == "smote"

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    business_scores, aucs, accuracies, thresholds = [], [], [], []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Preprocessing neuf + classifieur neuf a chaque pli
        preprocessor = preprocessor_factory()
        classifier = make_classifier(model_name, strategy, random_state)
        pipe = build_model_pipeline(preprocessor, classifier, use_smote, random_state)

        pipe.fit(X_train, y_train)
        proba_val = pipe.predict_proba(X_val)[:, 1]

        # Seuil optimal selon le cout metier, sur ce pli
        opt = find_optimal_threshold(y_val, proba_val)
        y_pred = (proba_val >= opt["threshold"]).astype(int)

        business_scores.append(opt["score"])
        thresholds.append(opt["threshold"])
        aucs.append(roc_auc_score(y_val, proba_val))
        accuracies.append(accuracy_score(y_val, y_pred))

    return {
        "model": model_name,
        "strategy": strategy,
        "business_score_mean": float(np.mean(business_scores)),
        "business_score_std": float(np.std(business_scores)),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "accuracy_mean": float(np.mean(accuracies)),
        "threshold_mean": float(np.mean(thresholds)),
        "business_scores_per_fold": business_scores,
        "thresholds_per_fold": thresholds,
    }
