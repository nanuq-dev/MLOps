"""Interpretabilite du modele de scoring avec SHAP.

Objectif de la mission : permettre a un charge d'etudes de comprendre le score
attribue a un client, pour la transparence. On distingue deux niveaux :

- Importance GLOBALE : quelles features pesent le plus dans les decisions du
  modele, tous clients confondus. Repond a "sur quoi le modele se fonde-t-il en
  general ?".

- Importance LOCALE : pour UN client donne, quelles features ont pousse son score
  vers le haut (risque) ou vers le bas (fiabilite). Repond a "pourquoi CE client
  a-t-il recu CE score ?".

SHAP (SHapley Additive exPlanations) attribue a chaque feature une contribution
au score, fondee sur la theorie des jeux (valeurs de Shapley). C'est la methode
de reference pour l'interpretabilite des modeles d'arbres.

Ces fonctions sont candidates a remonter dans nanuq.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_shap_values(
    model: Any,
    X: pd.DataFrame,
    max_samples: int | None = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Calcule les valeurs SHAP pour un modele d'arbres (LightGBM, RandomForest).

    Utilise TreeExplainer, optimise pour les modeles d'arbres (rapide et exact).
    Pour limiter le temps de calcul, on peut echantillonner X.

    Parameters
    ----------
    model : modele d'arbres entraine (ex. LGBMClassifier, RandomForestClassifier).
        Doit etre le classifieur final, pas le pipeline complet.
    X : features deja preprocessees (numeriques), telles que vues par le modele.
    max_samples : si defini, echantillonne au plus ce nombre de lignes.
    random_state : graine pour l'echantillonnage.

    Returns
    -------
    dict avec :
      - "shap_values" : matrice des valeurs SHAP (n_samples x n_features) ;
      - "X_sample" : l'echantillon de X utilise ;
      - "explainer" : l'objet SHAP explainer ;
      - "base_value" : la valeur de base (score moyen).
    """
    import shap

    # Echantillonnage pour limiter le cout de calcul
    if max_samples is not None and len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=random_state)
    else:
        X_sample = X.copy()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Pour la classification binaire, shap_values peut etre une liste [classe0, classe1]
    # ou un array 3D. On isole la classe 1 (defaut).
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)) and np.ndim(base_value) > 0:
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]

    return {
        "shap_values": shap_values,
        "X_sample": X_sample,
        "explainer": explainer,
        "base_value": base_value,
    }


def global_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """Classe les features par importance globale (moyenne des |valeurs SHAP|).

    L'importance globale d'une feature est la moyenne de la valeur absolue de ses
    contributions SHAP sur tous les clients : plus elle est elevee, plus la
    feature influence les decisions du modele.

    Returns
    -------
    DataFrame trie par importance decroissante (feature, importance).
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": mean_abs,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return importance.head(top_n)


def local_explanation(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    client_index: int,
    base_value: float,
    top_n: int = 10,
) -> dict[str, Any]:
    """Explique le score d'UN client : contributions de chaque feature.

    Parameters
    ----------
    shap_values : matrice des valeurs SHAP.
    X_sample : echantillon correspondant (memes lignes).
    client_index : position du client dans X_sample (0, 1, 2...).
    base_value : score de base du modele.
    top_n : nombre de features les plus contributives a retourner.

    Returns
    -------
    dict avec :
      - "contributions" : DataFrame (feature, valeur du client, contribution SHAP),
        trie par |contribution| decroissante ;
      - "base_value" : score de base ;
      - "prediction" : score final (base + somme des contributions).
    """
    client_shap = shap_values[client_index]
    client_values = X_sample.iloc[client_index]

    contributions = pd.DataFrame({
        "feature": X_sample.columns,
        "valeur_client": client_values.values,
        "contribution": client_shap,
    })
    contributions["abs_contribution"] = contributions["contribution"].abs()
    contributions = contributions.sort_values(
        "abs_contribution", ascending=False
    ).drop(columns="abs_contribution").reset_index(drop=True)

    prediction = float(base_value) + float(client_shap.sum())

    return {
        "contributions": contributions.head(top_n),
        "base_value": float(base_value),
        "prediction": prediction,
    }
