"""Genere un modele minimal pour les tests d'integration CI.

Utilise uniquement quand le vrai modele n'est pas disponible (ex. pointeur LFS
non resolu en CI). Permet a l'API de demarrer pour valider la stack.
NE PAS utiliser en production : ce modele n'a aucune valeur predictive.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

FEATURES = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT",
    "AMT_INCOME_TOTAL", "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED",
    "CNT_CHILDREN", "CNT_FAM_MEMBERS", "INCOME_CREDIT_PERC",
    "ANNUITY_INCOME_PERC", "PAYMENT_RATE", "INCOME_PER_PERSON", "DAYS_EMPLOYED_PERC",
]


def main():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    y = rng.integers(0, 2, 200)
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", LogisticRegression()),
    ]).fit(X, y)

    out = Path("api/model/model.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipe, "threshold": 0.09, "feature_names": FEATURES}, out)
    print(f"Modele de test genere : {out}")


if __name__ == "__main__":
    main()
