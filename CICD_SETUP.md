# Configuration du pipeline CI/CD

Guide pour activer le pipeline GitHub Actions et le déploiement automatique
sur Hugging Face Spaces.

## Vue d'ensemble du pipeline

Le fichier `.github/workflows/ci-cd.yml` définit trois étapes qui s'enchaînent
à chaque push sur la branche principale :

```
push sur main
    │
    ▼
┌─────────┐   si succès   ┌──────────┐   si succès   ┌──────────┐
│  test   │ ────────────► │  build   │ ────────────► │  deploy  │
│ pytest  │               │  Docker  │               │    HF    │
└─────────┘               └──────────┘               └──────────┘
```

- **test** : lance `pytest` (tous les tests). Bloquant : si un test échoue,
  rien d'autre ne se lance.
- **build** : construit l'image Docker (valide que le Dockerfile fonctionne).
- **deploy** : pousse le code vers Hugging Face Spaces, qui rebuild et sert
  l'API. Uniquement sur la branche `main`/`master`, pas sur les pull requests.

## Étape 1 — Créer le Space Hugging Face

1. Créer un compte sur https://huggingface.co
2. Créer un nouveau Space : **New → Space**
3. Choisir :
   - un nom (ex. `credit-scoring-api`)
   - SDK : **Docker**
   - visibilité : Public
4. Noter le nom d'utilisateur et le nom du Space.

## Étape 2 — Créer un token Hugging Face

1. Aller dans **Settings → Access Tokens** (https://huggingface.co/settings/tokens)
2. Créer un token avec le rôle **Write**.
3. Copier le token (il ne sera plus affiché ensuite).

## Étape 3 — Configurer les secrets GitHub

Dans le dépôt GitHub : **Settings → Secrets and variables → Actions → New
repository secret**. Créer trois secrets :

| Nom du secret | Valeur |
|---|---|
| `HF_TOKEN` | le token Hugging Face (rôle Write) |
| `HF_USERNAME` | le nom d'utilisateur Hugging Face |
| `HF_SPACE` | le nom du Space (ex. `credit-scoring-api`) |

> **Ne jamais mettre ces valeurs en clair dans le code.** Les secrets GitHub
> sont chiffrés et injectés uniquement au moment de l'exécution du pipeline.

## Étape 4 — Préparer les fichiers pour Hugging Face

Hugging Face Spaces attend :
- un `Dockerfile` (déjà présent) ;
- un `README.md` avec des métadonnées spécifiques en tête (voir `README_HF.md`,
  à renommer en `README.md` sur le Space, ou fusionner ses métadonnées).

**Port** : Hugging Face impose le port **7860**. Le `Dockerfile` utilise la
variable `PORT` (défaut 8000). Pour HF, s'assurer que le Space définit
`PORT=7860`, ou fixer directement `EXPOSE 7860` et le port dans la commande de
lancement. Le plus simple : ajouter `app_port: 7860` dans les métadonnées du
README HF (déjà fait dans `README_HF.md`).

## Étape 5 — Déclencher le pipeline

Un simple push sur la branche principale déclenche tout :

```bash
git add .
git commit -m "Ajout du pipeline CI/CD"
git push origin main
```

Suivre l'exécution dans l'onglet **Actions** du dépôt GitHub. Une fois le
déploiement terminé, l'API est accessible à :
`https://VOTRE-USERNAME-VOTRE-SPACE.hf.space`

## Vérifier le déploiement

```bash
# Sante de l'API deployee
curl https://VOTRE-USERNAME-VOTRE-SPACE.hf.space/health

# Documentation interactive
# Ouvrir https://VOTRE-USERNAME-VOTRE-SPACE.hf.space/docs
```

## Dépannage

- **Le déploiement échoue à l'authentification** : vérifier que `HF_TOKEN` a
  bien le rôle Write et que `HF_USERNAME`/`HF_SPACE` sont corrects.
- **Le Space ne démarre pas** : vérifier les logs du Space sur Hugging Face
  (onglet Logs). Souvent un problème de port (doit être 7860) ou de modèle
  manquant (`api/model/model.pkl` doit être commité ou généré).
- **Les tests échouent en CI mais passent en local** : vérifier que toutes les
  dépendances sont bien déclarées dans `pyproject.toml`.
