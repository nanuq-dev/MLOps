"""Tests de l'API de scoring.

Couvre les cas normaux ET les cas critiques exiges par le sujet :
- donnees manquantes pour un champ obligatoire ;
- valeurs hors plage (age positif, revenu nul) ;
- types incorrects (texte au lieu de nombre).

On utilise le TestClient de FastAPI (pas besoin de lancer un vrai serveur).
"""

import pytest
from fastapi.testclient import TestClient


# TestClient comme context manager : declenche le lifespan (chargement du modele).
# Sans le "with", le modele ne serait pas charge et les predictions renverraient 503.
#
# Deux prerequis sont assures avant de lancer le client :
# 1. une base SQLite temporaire (le logging est obligatoire, sinon /predict -> 503) ;
# 2. un modele valide (genere si absent, pour que le chargement reussisse).
@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    # 1. Base SQLite temporaire (isolee, propre a la session de test)
    db_file = tmp_path_factory.mktemp("db") / "test_monitoring.db"
    monkeypatch_module.setenv("DATABASE_URL", f"sqlite:///{db_file}")

    # 2. Garantir un modele valide
    from pathlib import Path
    model_path = Path("api/model/model.pkl")
    if not model_path.exists() or model_path.stat().st_size < 1000:
        import subprocess
        subprocess.run(["python", "scripts/make_test_model.py"], check=True)

    # Import APRES avoir fixe DATABASE_URL, pour que l'app lise la bonne base
    from api.app import app
    from fastapi.testclient import TestClient as _TestClient

    with _TestClient(app) as c:
        yield c


# monkeypatch a portee "module" (le monkeypatch standard est limite a "function")
@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


# Donnees d'un client valide (reutilisees dans plusieurs tests)
VALID_CLIENT = {
    "ext_source_1": 0.5,
    "ext_source_2": 0.6,
    "ext_source_3": 0.4,
    "amt_credit": 500000.0,
    "amt_income_total": 150000.0,
    "amt_annuity": 25000.0,
    "days_birth": -12000,
    "days_employed": -2000,
    "cnt_children": 0,
    "cnt_fam_members": 2.0,
}


# --------------------------------------------------------------------------- #
# Points de base
# --------------------------------------------------------------------------- #
def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "documentation" in r.json()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True  # modele factice charge


# --------------------------------------------------------------------------- #
# Prediction : cas normal
# --------------------------------------------------------------------------- #
def test_predict_valid_client(client):
    r = client.post("/predict", json=VALID_CLIENT)
    assert r.status_code == 200
    body = r.json()
    assert "probability" in body
    assert "decision" in body
    assert "decision_label" in body
    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision"] in (0, 1)


def test_predict_decision_label_coherent(client):
    r = client.post("/predict", json=VALID_CLIENT)
    body = r.json()
    if body["decision"] == 1:
        assert "refuse" in body["decision_label"].lower()
    else:
        assert "accorde" in body["decision_label"].lower()


# --------------------------------------------------------------------------- #
# Cas critiques : donnees manquantes
# --------------------------------------------------------------------------- #
def test_predict_missing_required_field(client):
    """Un champ obligatoire manquant (amt_credit) doit etre rejete (422)."""
    incomplete = {k: v for k, v in VALID_CLIENT.items() if k != "amt_credit"}
    r = client.post("/predict", json=incomplete)
    assert r.status_code == 422  # Unprocessable Entity (validation Pydantic)


def test_predict_optional_field_missing_ok(client):
    """Un champ optionnel manquant (ext_source_1) doit etre accepte."""
    partial = {k: v for k, v in VALID_CLIENT.items() if k != "ext_source_1"}
    r = client.post("/predict", json=partial)
    assert r.status_code == 200


# --------------------------------------------------------------------------- #
# Cas critiques : valeurs hors plage
# --------------------------------------------------------------------------- #
def test_predict_negative_income_rejected(client):
    """Un revenu negatif ou nul doit etre rejete (gt=0)."""
    bad = dict(VALID_CLIENT, amt_income_total=-1000)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_positive_age_rejected(client):
    """days_birth doit etre negatif (convention) : un positif est rejete."""
    bad = dict(VALID_CLIENT, days_birth=12000)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_ext_source_out_of_range(client):
    """Un score externe > 1 doit etre rejete (le=1)."""
    bad = dict(VALID_CLIENT, ext_source_1=1.5)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_negative_children_rejected(client):
    """Un nombre d'enfants negatif doit etre rejete (ge=0)."""
    bad = dict(VALID_CLIENT, cnt_children=-2)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


# --------------------------------------------------------------------------- #
# Cas critiques : types incorrects
# --------------------------------------------------------------------------- #
def test_predict_wrong_type_rejected(client):
    """Du texte la ou un nombre est attendu doit etre rejete."""
    bad = dict(VALID_CLIENT, amt_credit="beaucoup")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_empty_body_rejected(client):
    """Un corps vide doit etre rejete."""
    r = client.post("/predict", json={})
    assert r.status_code == 422