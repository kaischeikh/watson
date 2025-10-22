# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential ca-certificates tini && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
# (optional) if you have a README.md or constraints.txt, copy them too
COPY README.md ./

RUN pip install --upgrade pip && pip install -e .[dev]

# add project files
COPY . .

# Default runtime configuration can be overridden at build time or via docker compose
ARG OLLAMA_BASE_URL=http://host.docker.internal:11434
ARG DATABASE_URL=postgresql://watson:watson@db:5432/watson
ENV OLLAMA_BASE_URL=${OLLAMA_BASE_URL} \
    DATABASE_URL=${DATABASE_URL}

ENTRYPOINT ["/usr/bin/tini","--"]
CMD ["python","-m","watson.assistant","--backend","ollama","--model","llama3.1:8b"]
