---
title: Credit Scoring API
emoji: 💳
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# API de scoring crédit — Prêt à dépenser

API REST (FastAPI) qui prédit la probabilité de défaut d'un client et rend une
décision de crédit (accordé / refusé) selon un seuil métier optimisé.

Ce Space héberge l'API conteneurisée du projet de scoring crédit. Le modèle
sous-jacent est un modèle de classification entraîné sur le jeu de données
Home Credit Default Risk, avec un seuil de décision optimisé pour minimiser le
coût métier (un faux négatif coûtant 10 fois plus qu'un faux positif).

## Endpoints

| Méthode | Route | Description |
|---------|-------|-------------|
| GET | `/` | Page d'accueil de l'API |
| GET | `/health` | État de santé (API + modèle chargé) |
| POST | `/predict` | Prédiction pour un client |
| GET | `/docs` | Documentation interactive (Swagger) |

## Exemple d'appel

```bash
curl -X POST https://nanuq-dev-credit-scoring-api.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{
    "ext_source_1": 0.5,
    "ext_source_2": 0.6,
    "ext_source_3": 0.4,
    "amt_credit": 500000,
    "amt_income_total": 150000,
    "amt_annuity": 25000,
    "days_birth": -12000,
    "days_employed": -2000,
    "cnt_children": 0,
    "cnt_fam_members": 2.0
  }'
```

### Réponse

```json
{
  "probability": 0.087,
  "decision": 0,
  "decision_label": "Credit accorde",
  "threshold": 0.09
}
```

- `probability` : probabilité de défaut estimée (entre 0 et 1).
- `decision` : 1 = crédit refusé, 0 = crédit accordé.
- `threshold` : seuil métier appliqué pour la décision.

## Architecture

L'API charge le modèle **une seule fois au démarrage** (via le mécanisme
`lifespan` de FastAPI) pour de bonnes performances. Les entrées sont validées
par Pydantic (rejet des données manquantes, hors plage ou de mauvais type).

## Documentation complète

Voir la documentation interactive sur `/docs` une fois l'API démarrée.