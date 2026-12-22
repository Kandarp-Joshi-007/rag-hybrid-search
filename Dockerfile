# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    RAG_MODEL_CACHE_DIR=/models HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[tracing]"

COPY eval ./eval
COPY scripts ./scripts

# Bake the models into the image so containers start fast and work offline.
RUN python - <<'PY'
from rag.config import Settings
from rag.embeddings import make_encoders
from rag.retrieval.rerank import FastEmbedReranker
from rag.generation.verify import NLIScorer
s = Settings()
make_encoders(s)
FastEmbedReranker(s.rerank_model, "/models")
NLIScorer(s.nli_model, "/models", s.nli_revision)
PY

RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown -R app /app /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag.api.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
