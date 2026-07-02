"""Exporte le modele final depuis MLflow vers un fichier autonome pour l'API.

L'API ne depend ainsi pas de MLflow/SQLite en production : elle charge un simple
fichier .pkl. Lancer apres avoir enregistre le modele dans le registry (notebook 05).

Usage : uv run python scripts/export_model.py
"""

from pathlib import Path
import joblib
import mlflow

REGISTERED_NAME = "credit_scoring_model"
OUT = Path("api/model/model.pkl")


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # Charger le pipeline sklearn sous-jacent depuis le registry
    model_uri = f"models:/{REGISTERED_NAME}/latest"
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)

    # Recuperer le wrapper ThresholdModel (modele + seuil)
    wrapper = pyfunc_model._model_impl.python_model
    sk_model = wrapper.model
    threshold = wrapper.threshold

    # Liste des colonnes attendues (depuis la signature ou le modele)
    feature_names = list(sk_model.feature_names_in_) if hasattr(sk_model, "feature_names_in_") else []

    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": sk_model, "threshold": threshold, "feature_names": feature_names},
        OUT,
    )
    print(f"Modele exporte vers {OUT}")
    print(f"Seuil : {threshold}, features : {len(feature_names)}")


if __name__ == "__main__":
    main()
