# Makefile - raccourcis pour le projet (a executer dans Git Bash)
# Toutes les commandes passent par uv pour garantir l'environnement isole.
.PHONY: help install lint test data lab mlflow \
        export-model api api-prod \
        docker-build docker-run docker-stop docker-logs \
        hf-login hf-deploy hf-status \
        compose-up compose-down compose-clean compose-logs compose-ps grafana \
        clean

help:  ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

# --------------------------------------------------------------------------- #
# Chargement optionnel d'un fichier .env (pour les secrets locaux, non versionne)
# --------------------------------------------------------------------------- #
-include .env
export

# --------------------------------------------------------------------------- #
# Environnement & qualite
# --------------------------------------------------------------------------- #
install:  ## Cree l'environnement et installe les dependances
	uv sync

lint:  ## Verifie le style du code
	uv run ruff check src tests api

test:  ## Lance tous les tests
	uv run pytest -v

# --------------------------------------------------------------------------- #
# Donnees & modelisation (Partie 1)
# --------------------------------------------------------------------------- #
data:  ## Construit le dataset fusionne et le sauve dans data/processed/
	uv run python -m project_6.build_dataset

lab:  ## Lance Jupyter Lab
	uv run jupyter lab

mlflow:  ## Lance l'interface web MLflow (http://localhost:5000)
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# --------------------------------------------------------------------------- #
# API (Partie 2 - Phase A)
# --------------------------------------------------------------------------- #
export-model:  ## Exporte le modele MLflow vers un fichier autonome pour l'API
	uv run python scripts/export_model.py

export-reference:  ## Exporte l'echantillon de reference pour le monitoring de drift
	uv run python scripts/export_reference.py

api:  ## Lance l'API en mode developpement (rechargement auto) sur :8000
	uv run uvicorn api.app:app --reload --port 8000

api-prod:  ## Lance l'API en mode production (sans rechargement)
	uv run uvicorn api.app:app --host 0.0.0.0 --port 8000

# --------------------------------------------------------------------------- #
# Docker (Partie 2 - Phase B)
# --------------------------------------------------------------------------- #
IMAGE = credit-scoring-api
CONTAINER = credit-scoring-api

docker-build:  ## Construit l'image Docker de l'API
	docker build -t $(IMAGE) .

docker-run:  ## Lance le conteneur (API sur http://localhost:8000)
	docker run -d --name $(CONTAINER) -p 8000:8000 $(IMAGE)

docker-stop:  ## Arrete et supprime le conteneur
	docker stop $(CONTAINER) 2>/dev/null || true
	docker rm $(CONTAINER) 2>/dev/null || true

docker-logs:  ## Affiche les logs du conteneur
	docker logs -f $(CONTAINER)

# --------------------------------------------------------------------------- #
# Deploiement Hugging Face (Partie 2 - Phase C)
# --------------------------------------------------------------------------- #
# Les secrets (HF_TOKEN, HF_USERNAME, HF_SPACE) proviennent de l'environnement
# ou d'un fichier .env NON versionne. Ne JAMAIS ecrire le token dans le Makefile.

hf-check:  ## Verifie que les variables HF sont definies
	@test -n "$(HF_TOKEN)" || (echo "ERREUR : HF_TOKEN non defini (voir .env)"; exit 1)
	@test -n "$(HF_USERNAME)" || (echo "ERREUR : HF_USERNAME non defini"; exit 1)
	@test -n "$(HF_SPACE)" || (echo "ERREUR : HF_SPACE non defini"; exit 1)
	@echo "Variables HF OK (user=$(HF_USERNAME), space=$(HF_SPACE))"

hf-login:  ## (Optionnel) Connecte le CLI HF - utile seulement pour le CLI, PAS pour deployer
	@test -n "$(HF_TOKEN)" || (echo "ERREUR : HF_TOKEN non defini (voir .env)"; exit 1)
	uvx --from huggingface_hub huggingface-cli login --token $(HF_TOKEN)

hf-deploy: hf-check  ## Deploie manuellement le code vers le Space Hugging Face
	@echo "Deploiement vers huggingface.co/spaces/$(HF_USERNAME)/$(HF_SPACE)..."
	@git remote remove space 2>/dev/null || true
	@git remote add space "https://$(HF_USERNAME):$(HF_TOKEN)@huggingface.co/spaces/$(HF_USERNAME)/$(HF_SPACE)"
	@git push --force space HEAD:main || (git remote remove space; echo "Echec du push (voir ci-dessus)"; exit 1)
	@git remote remove space
	@echo "Deploiement termine : https://$(HF_USERNAME)-$(HF_SPACE).hf.space"

hf-status: hf-check  ## Affiche l'URL du Space deploye
	@echo "Space  : https://huggingface.co/spaces/$(HF_USERNAME)/$(HF_SPACE)"
	@echo "API    : https://$(HF_USERNAME)-$(HF_SPACE).hf.space"
	@echo "Docs   : https://$(HF_USERNAME)-$(HF_SPACE).hf.space/docs"

# --------------------------------------------------------------------------- #
# Stack de monitoring (Partie 2 - Phase D) : docker-compose
# --------------------------------------------------------------------------- #
compose-up:  ## Lance la stack complete (API + PostgreSQL) en arriere-plan
	docker compose up --build -d

compose-down:  ## Arrete la stack (les donnees sont conservees)
	docker compose down

compose-clean:  ## Arrete la stack ET efface les donnees PostgreSQL
	docker compose down -v

compose-logs:  ## Affiche les logs de la stack
	docker compose logs -f

compose-ps:  ## Affiche l'etat des services de la stack
	docker compose ps

grafana:  ## Rappelle l'URL de Grafana (apres compose-up)
	@echo "Grafana  : http://localhost:3000  (admin / admin)"
	@echo "API      : http://localhost:8000/docs"
	@echo "Postgres : localhost:5432 (scoring / scoring_pwd)"

# --------------------------------------------------------------------------- #
# Nettoyage
# --------------------------------------------------------------------------- #
clean:  ## Supprime les fichiers temporaires Python
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
