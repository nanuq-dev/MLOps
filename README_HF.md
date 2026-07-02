---
title: Credit Scoring API
emoji: 💳
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# API de scoring credit - Pret a depenser

API FastAPI qui predit la probabilite de defaut d'un client et rend une
decision de credit (accorde/refuse) selon un seuil metier optimise.

## Endpoints

- `GET /` : accueil
- `GET /health` : etat de sante de l'API
- `POST /predict` : prediction de score pour un client
- `GET /docs` : documentation interactive (Swagger)

## Exemple d'appel

```bash
curl -X POST https://VOTRE-SPACE.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"ext_source_1":0.5,"ext_source_2":0.6,"ext_source_3":0.4,
       "amt_credit":500000,"amt_income_total":150000,"amt_annuity":25000,
       "days_birth":-12000,"days_employed":-2000,"cnt_children":0,
       "cnt_fam_members":2.0}'
```
