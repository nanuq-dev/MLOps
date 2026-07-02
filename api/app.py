"""API FastAPI de scoring credit — "Pret a depenser".

Expose le modele de scoring via une API REST. Points cles :
- le modele est charge UNE SEULE FOIS au demarrage (via lifespan), jamais a
  chaque requete (point de vigilance du sujet : performance et scalabilite) ;
- validation des entrees par Pydantic (rejette donnees manquantes/aberrantes) ;
- gestion d'erreurs explicite ;
- documentation Swagger auto-generee (accessible sur /docs).

Lancement local :
    uvicorn api.app:app --reload

Documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pathlib import Path

from api.schemas import ClientFeatures, HealthResponse, PredictionResponse
from api import predictor
from api import database

# Logging structure (utile pour le monitoring, Phase D)
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
)
logger = logging.getLogger("scoring_api")

# Etat partage : le modele charge une fois pour toute la duree de vie de l'API
STATE: dict = {"bundle": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modele au demarrage, le libere a l'arret.

    C'est le mecanisme recommande par FastAPI pour charger une ressource
    couteuse UNE SEULE FOIS. Le modele reste en memoire et sert toutes les
    requetes, ce qui evite de le recharger a chaque appel (lent et couteux).
    """
    try:
        STATE["bundle"] = predictor.load_model()
        logger.info("Modele charge avec succes au demarrage")
        # Initialise la base de donnees de monitoring (cree la table si besoin)
        database.init_engine()
        logger.info("Base de donnees de monitoring initialisee")
    except Exception as e:
        logger.error(f"Echec du chargement du modele : {e}")
        STATE["bundle"] = None
    yield
    STATE["bundle"] = None
    logger.info("API arretee, modele libere")


app = FastAPI(
    title="API de scoring credit - Pret a depenser",
    description="Predit la probabilite de defaut d'un client et rend une decision "
                "de credit (accorde/refuse) selon un seuil metier optimise.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["general"])
def root():
    """Point d'accueil de l'API."""
    return {
        "message": "API de scoring credit - Pret a depenser",
        "documentation": "/docs",
        "sante": "/health",
        "interface": "/form",
    }

@app.get("/form", response_class=HTMLResponse, tags=["interface"])
def form():
    """Interface web de saisie pour tester les predictions.

    Sert une page HTML avec un formulaire qui appelle l'endpoint /predict.
    Accessible dans le navigateur : http://localhost:8000/form
    """
    html_path = Path(__file__).parent / "static" / "form.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["general"])
def health():
    """Point de sante : verifie que l'API tourne et que le modele est charge."""
    return HealthResponse(
        status="ok",
        model_loaded=STATE["bundle"] is not None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(client: ClientFeatures):
    """Predit le score d'un client et rend la decision de credit.

    Recoit les caracteristiques d'un client, retourne la probabilite de defaut
    et la decision metier (accorde/refuse) selon le seuil optimise.
    """
    bundle = STATE["bundle"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Modele non disponible. Verifier le chargement au demarrage.",
        )

    start = time.perf_counter()
    try:
        result = predictor.predict(bundle, client.model_dump())
    except Exception as e:
        logger.error(f"Erreur de prediction : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur de prediction : {e}")

    latency_ms = (time.perf_counter() - start) * 1000

    # Enregistrement OBLIGATOIRE en base (stockage des donnees de production)
    try:
        database.log_prediction(
            features=client.model_dump(),
            probability=result["probability"],
            decision=result["decision"],
            threshold=result["threshold"],
            latency_ms=latency_ms,
        )
    except Exception as e:
        logger.error(f"Echec de l'enregistrement en base : {e}")
        raise HTTPException(
            status_code=503,
            detail="Service de stockage indisponible (logging obligatoire).",
        )

    # Log structure applicatif (complementaire a la base)
    logger.info(
        f'{{"event":"prediction","probability":{result["probability"]:.4f},'
        f'"decision":{result["decision"]},"latency_ms":{latency_ms:.2f}}}'
    )

    return PredictionResponse(**result)


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    """Capture les erreurs imprevues et renvoie une reponse propre."""
    logger.error(f"Erreur non geree : {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Erreur interne du serveur"},
    )