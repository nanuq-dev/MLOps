"""Logique metier de l'API : chargement du modele et preparation des features.

Separe du fichier principal (app.py) pour rester testable independamment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Chemin du modele autonome (exporte depuis MLflow par scripts/export_model.py)
MODEL_PATH = Path(__file__).parent / "model" / "model.pkl"


def load_model(path: Path | str = MODEL_PATH) -> dict[str, Any]:
    """Charge le modele et son seuil depuis un fichier autonome.

    Le fichier contient un dict {"model": pipeline, "threshold": float,
    "feature_names": [...]}. Charge UNE SEULE FOIS au demarrage de l'API
    (voir app.py), jamais a chaque requete.
    """
    import joblib

    bundle = joblib.load(path)
    return bundle


def build_feature_row(client: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Construit la ligne de features attendue par le modele a partir des donnees client.

    L'API expose un sous-ensemble de features "parlantes". Le modele, lui, attend
    TOUTES les colonnes vues a l'entrainement. On construit donc une ligne complete :
    - les features fournies par le client sont placees a leur colonne ;
    - les features metier derivees sont recalculees ;
    - les colonnes manquantes sont mises a NaN (le pipeline les imputera).

    Parameters
    ----------
    client : donnees du client (dict issu du schema Pydantic).
    feature_names : liste complete des colonnes attendues par le modele.

    Returns
    -------
    DataFrame d'une ligne, avec toutes les colonnes attendues.
    """
    # Ligne vide avec toutes les colonnes attendues (NaN par defaut)
    row = pd.DataFrame([{col: np.nan for col in feature_names}])

    # Mapping des champs API -> colonnes du modele
    mapping = {
        "EXT_SOURCE_1": client.get("ext_source_1"),
        "EXT_SOURCE_2": client.get("ext_source_2"),
        "EXT_SOURCE_3": client.get("ext_source_3"),
        "AMT_CREDIT": client.get("amt_credit"),
        "AMT_INCOME_TOTAL": client.get("amt_income_total"),
        "AMT_ANNUITY": client.get("amt_annuity"),
        "DAYS_BIRTH": client.get("days_birth"),
        "DAYS_EMPLOYED": client.get("days_employed"),
        "CNT_CHILDREN": client.get("cnt_children"),
        "CNT_FAM_MEMBERS": client.get("cnt_fam_members"),
    }
    for col, val in mapping.items():
        if col in row.columns and val is not None:
            row.at[0, col] = val

    # Features metier derivees (memes formules que data.py)
    def safe_div(a, b):
        return a / b if (b not in (0, None) and a is not None) else np.nan

    derived = {
        "INCOME_CREDIT_PERC": safe_div(client.get("amt_income_total"), client.get("amt_credit")),
        "ANNUITY_INCOME_PERC": safe_div(client.get("amt_annuity"), client.get("amt_income_total")),
        "PAYMENT_RATE": safe_div(client.get("amt_annuity"), client.get("amt_credit")),
        "INCOME_PER_PERSON": safe_div(client.get("amt_income_total"), client.get("cnt_fam_members")),
        "DAYS_EMPLOYED_PERC": safe_div(client.get("days_employed"), client.get("days_birth")),
    }
    for col, val in derived.items():
        if col in row.columns:
            row.at[0, col] = val

    return row


def predict(bundle: dict[str, Any], client: dict[str, Any]) -> dict[str, Any]:
    """Effectue la prediction pour un client : probabilite + decision metier.

    Applique le seuil metier embarque dans le bundle.
    """
    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_names = bundle["feature_names"]

    X = build_feature_row(client, feature_names)
    proba = float(model.predict_proba(X)[:, 1][0])
    decision = int(proba >= threshold)

    return {
        "probability": proba,
        "decision": decision,
        "decision_label": "Credit refuse" if decision == 1 else "Credit accorde",
        "threshold": float(threshold),
    }
