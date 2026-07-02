# Service de monitoring du data drift (Evidently)
FROM python:3.11-slim

WORKDIR /app

# libgomp requis par certaines dependances de calcul
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY drift_monitor.py service.py ./

CMD ["python", "service.py"]
