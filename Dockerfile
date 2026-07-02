# Dockerfile - conteneurisation de l'API de scoring credit
#
# Image legere basee sur Python 3.11 slim. On installe uniquement ce qui est
# necessaire a l'API en production (pas les libs de notebook/dev).
#
# Bonnes pratiques appliquees :
# - image slim (leger, surface d'attaque reduite) ;
# - utilisateur non-root (securite) ;
# - couches de cache optimisees (dependances installees avant le code) ;
# - le modele est copie dans l'image (API autonome, pas de dependance externe).

FROM python:3.11-slim

# Variables d'environnement Python (pas de .pyc, sortie non bufferisee)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Repertoire de travail
WORKDIR /app

# Installer les dependances SYSTEME requises par LightGBM (libgomp = OpenMP)
# L'image slim ne les inclut pas ; sans elles, le chargement du modele echoue avec
# "libgomp.so.1: cannot open shared object file".
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Installer les dependances d'abord (meilleure mise en cache Docker :
# cette couche n'est reconstruite que si requirements-api.txt change)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copier le code de l'API, le modele exporte, et le package source
COPY api/ ./api/
COPY src/ ./src/

# Rendre le package project_6 importable
ENV PYTHONPATH=/app/src:/app

# Creer un utilisateur non-root et lui donner la propriete du repertoire
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Port expose (Hugging Face Spaces utilise 7860 par defaut, configurable)
EXPOSE 7860

# Verification de sante integree a Docker
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}/health')" || exit 1

# Lancement de l'API. On utilise le port depuis la variable d'environnement
# (permet d'adapter au port impose par la plateforme de deploiement).
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT}"]