"""Optimisation des hyperparametres sur le SCORE METIER (Optuna).

Point cle de la mission : on n'optimise pas les hyperparametres selon l'AUC ou
l'accuracy, mais selon le SCORE METIER (cout FN=10x FP au seuil optimal). C'est
la coherence exigee par Michael : "choisir le meilleur modele ET ses meilleurs
hyperparametres" via le score metier.

On utilise Optuna plutot que GridSearchCV car, sur 307k lignes, une recherche
exhaustive serait tres couteuse. Optuna explore intelligemment l'espace (TPE :
Tree-structured Parzen Estimator) et converge plus vite vers de bonnes valeurs.

Pour chaque jeu d'hyperparametres propose par Optuna, on evalue le modele par
validation croisee stratifiee (reutilise `evaluate_model_cv`), et on renvoie le
score metier moyen a maximiser.

Ces fonctions sont candidates a remonter dans nanuq.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import optuna

from project_6.modeling import build_model_pipeline, make_classifier
from project_6.business import find_optimal_threshold
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# Optuna est verbeux par defaut ; on reduit le bruit
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _score_params_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    preprocessor_factory: Callable[[], Any],
    model_name: str,
    strategy: str,
    params: dict[str, Any],
    cv: int,
    random_state: int,
) -> float:
    """Evalue un jeu d'hyperparametres par CV stratifiee, renvoie le score metier moyen.

    Reprend la logique de evaluate_model_cv mais en injectant des hyperparametres
    personnalises dans le classifieur.
    """
    y = np.asarray(y)
    use_smote = strategy == "smote"
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    scores = []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        preprocessor = preprocessor_factory()
        classifier = make_classifier(model_name, strategy, random_state)
        # Injecter les hyperparametres proposes
        classifier.set_params(**params)

        pipe = build_model_pipeline(preprocessor, classifier, use_smote, random_state)
        pipe.fit(X_train, y_train)
        proba_val = pipe.predict_proba(X_val)[:, 1]

        opt = find_optimal_threshold(y_val, proba_val)
        scores.append(opt["score"])

    return float(np.mean(scores))


def suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    """Definit l'espace de recherche des hyperparametres selon le modele.

    Les plages sont choisies selon les bonnes pratiques pour chaque famille.
    """
    if model_name == "logreg":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        }
    if model_name == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if model_name == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
    raise ValueError(f"Modele inconnu : {model_name}")


def optimize_hyperparameters(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    preprocessor_factory: Callable[[], Any],
    model_name: str,
    strategy: str,
    n_trials: int = 30,
    cv: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Optimise les hyperparametres pour MAXIMISER le score metier.

    Parameters
    ----------
    X, y : donnees.
    preprocessor_factory : fonction renvoyant un preprocessing neuf.
    model_name : "logreg", "rf", "lgbm".
    strategy : "class_weight" ou "smote".
    n_trials : nombre d'essais Optuna.
    cv : nombre de plis pour l'evaluation de chaque essai.

    Returns
    -------
    dict avec :
      - "best_params" : meilleurs hyperparametres trouves ;
      - "best_score" : meilleur score metier (CV) ;
      - "study" : l'objet Optuna complet (pour visualisations) ;
      - "n_trials" : nombre d'essais realises.
    """
    y = np.asarray(y)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        return _score_params_cv(
            X, y, preprocessor_factory, model_name, strategy, params, cv, random_state
        )

    # Sampler reproductible
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return {
        "best_params": study.best_params,
        "best_score": study.best_value,
        "study": study,
        "n_trials": len(study.trials),
    }
