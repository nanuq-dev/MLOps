"""Serving du modele de scoring avec seuil metier (MLflow).

Probleme a resoudre : un modele de classification expose par defaut une
PROBABILITE (ou une classe au seuil 0.5). Or la decision metier de "Pret a
depenser" depend d'un SEUIL OPTIMAL specifique (qui minimise le cout FN=10x FP),
generalement different de 0.5.

Pour que ce seuil voyage AVEC le modele jusqu'au serving, on emballe le modele
dans un wrapper `mlflow.pyfunc` : a la prediction, le wrapper applique lui-meme
le seuil et renvoie la DECISION (0/1) en plus de la probabilite. Ainsi, un client
qui interroge l'API obtient directement une decision coherente avec le metier,
sans avoir a connaitre le seuil.

Ce module est specifique au projet (il encode la logique de decision metier),
mais le wrapper est suffisamment generique pour etre remonte dans nanuq.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import mlflow.pyfunc


class ThresholdModel(mlflow.pyfunc.PythonModel):
    """Wrapper MLflow qui applique un seuil de decision metier.

    Emballe un modele scikit-learn entraine (avec predict_proba) et un seuil.
    A la prediction, renvoie un DataFrame avec :
      - probability : la probabilite de defaut (classe 1) ;
      - decision : 1 si probability >= seuil (credit refuse), 0 sinon (accorde).

    Le seuil est stocke dans l'objet et serialise avec le modele : il est donc
    disponible au serving sans configuration supplementaire.
    """

    def __init__(self, model: Any, threshold: float):
        self.model = model
        self.threshold = float(threshold)

    def predict(self, context, model_input: pd.DataFrame) -> pd.DataFrame:
        # Probabilite de la classe 1 (defaut)
        proba = self.model.predict_proba(model_input)[:, 1]
        decision = (proba >= self.threshold).astype(int)
        return pd.DataFrame({
            "probability": proba,
            "decision": decision,
        })


def log_threshold_model(
    fitted_model: Any,
    threshold: float,
    artifact_path: str = "model",
    registered_model_name: str | None = None,
    input_example: pd.DataFrame | None = None,
) -> Any:
    """Logge le modele emballe (modele + seuil) dans MLflow, et l'enregistre.

    Parameters
    ----------
    fitted_model : pipeline/modele sklearn deja entraine.
    threshold : seuil de decision metier optimal.
    artifact_path : nom du dossier d'artefact dans le run.
    registered_model_name : si fourni, enregistre le modele dans le model registry
        sous ce nom (cree une nouvelle version).
    input_example : exemple d'entree pour inferer la signature.

    Returns
    -------
    Le ModelInfo retourne par mlflow.pyfunc.log_model.
    """
    wrapper = ThresholdModel(fitted_model, threshold)

    return mlflow.pyfunc.log_model(
        python_model=wrapper,
        artifact_path=artifact_path,
        registered_model_name=registered_model_name,
        input_example=input_example,
    )


def predict_decision(
    wrapper: ThresholdModel,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Raccourci local (hors MLflow) pour tester le wrapper : renvoie proba+decision."""
    return wrapper.predict(None, X)
