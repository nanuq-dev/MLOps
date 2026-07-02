"""Stockage des predictions de production dans PostgreSQL (via SQLAlchemy).

Chaque appel a l'API est enregistre : les features d'entree, la probabilite et
la decision predites, la latence, et l'horodatage. Ces donnees constituent la
"solution de stockage des donnees de production" et alimentent :
- le dashboard Grafana (monitoring temps reel) ;
- l'analyse de data drift Evidently (comparaison prod vs entrainement).

La connexion est configuree par la variable d'environnement DATABASE_URL, par
exemple : postgresql+psycopg://user:password@postgres:5432/monitoring
En l'absence de cette variable, on utilise SQLite en local (pratique pour les
tests et le developpement sans PostgreSQL).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Column, DateTime, Float, Integer, String, Text, create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class PredictionLog(Base):
    """Une ligne = une prediction servie par l'API."""

    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), nullable=False,
                       default=lambda: datetime.now(timezone.utc))
    # Entrees du client, stockees en JSON (souple : le schema peut evoluer)
    features = Column(Text, nullable=False)
    # Sorties du modele
    probability = Column(Float, nullable=False)
    decision = Column(Integer, nullable=False)
    threshold = Column(Float, nullable=False)
    # Metrique operationnelle
    latency_ms = Column(Float, nullable=False)


# --------------------------------------------------------------------------- #
# Configuration de la connexion
# --------------------------------------------------------------------------- #
def get_database_url() -> str:
    """Retourne l'URL de connexion (PostgreSQL en prod, SQLite par defaut)."""
    return os.environ.get(
        "DATABASE_URL",
        "sqlite:///./monitoring.db",  # defaut local, sans PostgreSQL
    )


# Engine et session (crees au chargement du module)
_engine = None
_SessionLocal = None


def init_engine(database_url: str | None = None):
    """Initialise l'engine et cree les tables si besoin.

    Appele au demarrage de l'API. Idempotent : peut etre rappele sans risque.
    """
    global _engine, _SessionLocal
    url = database_url or get_database_url()
    # check_same_thread=False requis pour SQLite avec FastAPI (multi-thread)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(_engine)
    return _engine


def get_session():
    """Retourne une nouvelle session de base de donnees."""
    if _SessionLocal is None:
        init_engine()
    return _SessionLocal()


# --------------------------------------------------------------------------- #
# Ecriture d'un log
# --------------------------------------------------------------------------- #
def log_prediction(
    features: dict,
    probability: float,
    decision: int,
    threshold: float,
    latency_ms: float,
) -> None:
    """Enregistre une prediction dans la base.

    Le logging etant OBLIGATOIRE (choix d'architecture), une erreur ici doit
    remonter : on ne masque pas un echec d'ecriture.
    """
    session = get_session()
    try:
        entry = PredictionLog(
            features=json.dumps(features),
            probability=probability,
            decision=decision,
            threshold=threshold,
            latency_ms=latency_ms,
        )
        session.add(entry)
        session.commit()
    finally:
        session.close()


def count_predictions() -> int:
    """Retourne le nombre de predictions enregistrees (utile pour les tests)."""
    session = get_session()
    try:
        return session.query(PredictionLog).count()
    finally:
        session.close()
