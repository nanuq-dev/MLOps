"""Tests du stockage des predictions en base (SQLite pour les tests)."""

import json
import os

import pytest


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Configure une base SQLite temporaire pour chaque test."""
    db_file = tmp_path / "test_monitoring.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    # Reimporter/reinitialiser le module database avec la nouvelle URL
    from api import database
    database.init_engine(f"sqlite:///{db_file}")
    return database


def test_init_creates_table(temp_db):
    """L'initialisation doit creer la table sans erreur."""
    assert temp_db.count_predictions() == 0


def test_log_prediction_stored(temp_db):
    """Une prediction enregistree doit apparaitre en base."""
    temp_db.log_prediction(
        features={"amt_credit": 500000, "ext_source_1": 0.5},
        probability=0.087,
        decision=0,
        threshold=0.09,
        latency_ms=12.5,
    )
    assert temp_db.count_predictions() == 1


def test_log_multiple_predictions(temp_db):
    """Plusieurs predictions doivent toutes etre enregistrees."""
    for i in range(5):
        temp_db.log_prediction(
            features={"amt_credit": 100000 + i},
            probability=0.1 * i,
            decision=i % 2,
            threshold=0.09,
            latency_ms=10.0 + i,
        )
    assert temp_db.count_predictions() == 5


def test_features_stored_as_json(temp_db):
    """Les features doivent etre stockees en JSON recuperable."""
    features = {"amt_credit": 500000, "ext_source_1": 0.5, "cnt_children": 2}
    temp_db.log_prediction(
        features=features, probability=0.2, decision=0,
        threshold=0.09, latency_ms=8.0,
    )
    session = temp_db.get_session()
    try:
        row = session.query(temp_db.PredictionLog).first()
        recovered = json.loads(row.features)
        assert recovered == features
        assert row.probability == 0.2
        assert row.latency_ms == 8.0
    finally:
        session.close()


def test_default_url_is_sqlite(monkeypatch):
    """Sans DATABASE_URL, on doit tomber sur SQLite par defaut."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from api import database
    assert database.get_database_url().startswith("sqlite")
