"""Service de monitoring du data drift.

Tourne en continu dans la stack docker-compose. Periodiquement :
1. charge un jeu de reference (echantillon d'entrainement) ;
2. charge les donnees de production depuis PostgreSQL ;
3. calcule le drift avec Evidently ;
4. ecrit les metriques dans la table drift_metrics (lue par Grafana).

Le jeu de reference est charge depuis un fichier Parquet monte dans le conteneur
(echantillon des donnees d'entrainement). En son absence, le service attend.

Variables d'environnement :
- DATABASE_URL : connexion PostgreSQL ;
- REFERENCE_PATH : chemin du parquet de reference (defaut /app/reference.parquet) ;
- DRIFT_INTERVAL_SECONDS : intervalle entre deux calculs (defaut 60) ;
- MIN_PRODUCTION_ROWS : nombre minimal de predictions avant de calculer (defaut 20).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

import drift_monitor as dm

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
)
logger = logging.getLogger("drift_service")


def get_config():
    return {
        "database_url": os.environ.get(
            "DATABASE_URL",
            "postgresql+psycopg://scoring:scoring_pwd@postgres:5432/monitoring",
        ),
        "reference_path": os.environ.get("REFERENCE_PATH", "/app/reference.parquet"),
        "interval": int(os.environ.get("DRIFT_INTERVAL_SECONDS", "60")),
        "min_rows": int(os.environ.get("MIN_PRODUCTION_ROWS", "20")),
    }


def load_reference(path: str) -> pd.DataFrame | None:
    """Charge le jeu de reference (echantillon d'entrainement)."""
    p = Path(path)
    if not p.exists():
        logger.warning(f"Jeu de reference introuvable : {path}")
        return None
    df = pd.read_parquet(p)
    # Ne garder que les colonnes suivies pour le drift
    common = [c for c in dm.MONITORED_FEATURES if c in df.columns]
    return df[common]


def main():
    config = get_config()
    logger.info(f"Demarrage du service de drift (intervalle {config['interval']}s)")

    engine = create_engine(config["database_url"], pool_pre_ping=True)

    # Attendre que la reference soit disponible
    reference = None
    while reference is None:
        reference = load_reference(config["reference_path"])
        if reference is None:
            logger.info("En attente du jeu de reference...")
            time.sleep(10)
    logger.info(f"Reference chargee : {len(reference)} lignes, {len(reference.columns)} features")

    # Boucle de monitoring
    while True:
        try:
            production = dm.load_production_data(engine)
            if len(production) < config["min_rows"]:
                logger.info(
                    f"Pas assez de donnees de production "
                    f"({len(production)}/{config['min_rows']}), attente..."
                )
            else:
                metrics = dm.compute_drift(reference, production)
                dm.save_drift_metric(engine, metrics)
                logger.info(
                    f"Drift calcule : {metrics['drifted_features']}/"
                    f"{metrics['total_features']} features driftees "
                    f"(part {metrics['drift_share']:.1%}, "
                    f"dataset_drift={metrics['dataset_drift']})"
                )
        except Exception as e:
            logger.error(f"Erreur lors du calcul de drift : {e}")

        time.sleep(config["interval"])


if __name__ == "__main__":
    main()
