"""Calcul du data drift avec Evidently et ecriture des metriques en base.

Ce module constitue le coeur du service de monitoring de drift :
1. il lit les donnees de PRODUCTION depuis la table prediction_logs (PostgreSQL) ;
2. il les compare a un jeu de REFERENCE (echantillon des donnees d'entrainement) ;
3. il calcule les metriques de drift avec Evidently (part de features driftees) ;
4. il ecrit ces metriques dans la table drift_metrics, lue ensuite par Grafana.

Le "data drift" mesure si la distribution des clients en production s'eloigne de
celle vue a l'entrainement. Un drift eleve signale que le modele voit des profils
differents de ceux sur lesquels il a appris : ses predictions deviennent moins
fiables, et un reentrainement peut etre necessaire.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import (
    Column, DateTime, Float, Integer, create_engine, text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset

Base = declarative_base()


class DriftMetric(Base):
    """Une ligne = un calcul de drift a un instant donne."""

    __tablename__ = "drift_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), nullable=False,
                       default=lambda: datetime.now(timezone.utc))
    # Nombre de predictions de production analysees
    n_production = Column(Integer, nullable=False)
    # Nombre et part de features ayant drifte
    drifted_features = Column(Integer, nullable=False)
    total_features = Column(Integer, nullable=False)
    drift_share = Column(Float, nullable=False)
    # Indicateur global : True si le jeu est considere comme drifte
    dataset_drift = Column(Integer, nullable=False)  # 0 ou 1


# Colonnes numeriques suivies pour le drift (features exposees par l'API)
MONITORED_FEATURES = [
    "ext_source_1", "ext_source_2", "ext_source_3",
    "amt_credit", "amt_income_total", "amt_annuity",
    "days_birth", "days_employed", "cnt_children", "cnt_fam_members",
]


def load_production_data(engine, limit: int = 1000) -> pd.DataFrame:
    """Charge les dernieres predictions de production depuis prediction_logs.

    Les features sont stockees en JSON : on les deserialise en colonnes.
    """
    query = text(
        "SELECT features FROM prediction_logs "
        "ORDER BY timestamp DESC LIMIT :limit"
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"limit": limit}).fetchall()

    if not rows:
        return pd.DataFrame()

    records = [json.loads(r[0]) for r in rows]
    return pd.DataFrame(records)


def compute_drift(
    reference: pd.DataFrame,
    production: pd.DataFrame,
    features: list[str] | None = None,
) -> dict:
    """Calcule les metriques de drift entre reference et production.

    Returns
    -------
    dict avec drifted_features, total_features, drift_share, dataset_drift.
    """
    features = features or MONITORED_FEATURES
    # Ne garder que les colonnes presentes dans les deux jeux
    common = [c for c in features if c in reference.columns and c in production.columns]

    data_def = DataDefinition(numerical_columns=common)
    ref_ds = Dataset.from_pandas(reference[common], data_definition=data_def)
    prod_ds = Dataset.from_pandas(production[common], data_definition=data_def)

    report = Report([DataDriftPreset()])
    result = report.run(reference_data=ref_ds, current_data=prod_ds)
    summary = result.dict()

    # La premiere metrique du preset donne le resume : count + share des features driftees
    drift_summary = summary["metrics"][0]["value"]
    drifted = int(drift_summary["count"])
    share = float(drift_summary["share"])
    total = len(common)

    # Convention : drift du dataset si plus de 50% des features ont drifte
    dataset_drift = 1 if share > 0.5 else 0

    return {
        "drifted_features": drifted,
        "total_features": total,
        "drift_share": share,
        "dataset_drift": dataset_drift,
        "n_production": len(production),
    }


def save_drift_metric(engine, metrics: dict) -> None:
    """Ecrit un resultat de drift dans la table drift_metrics."""
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        entry = DriftMetric(
            n_production=metrics["n_production"],
            drifted_features=metrics["drifted_features"],
            total_features=metrics["total_features"],
            drift_share=metrics["drift_share"],
            dataset_drift=metrics["dataset_drift"],
        )
        session.add(entry)
        session.commit()
    finally:
        session.close()
