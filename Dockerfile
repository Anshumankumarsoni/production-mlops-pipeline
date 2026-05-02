# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Builder — install deps into isolated prefix
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip install --upgrade pip --no-cache-dir \
 && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: Runtime — lean image, non-root user
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

LABEL maintainer="mlops-team@example.com"
LABEL org.opencontainers.image.title="MLOps Model Serving API"
LABEL org.opencontainers.image.description="FastAPI model inference service"

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

RUN groupadd -r mlops && useradd -r -g mlops -d /app -s /sbin/nologin mlops

WORKDIR /app

COPY src/       ./src/
COPY main.py    ./main.py
COPY models/    ./models/
COPY data/      ./data/

RUN chown -R mlops:mlops /app

USER mlops

ENV APP_ENV=production \
    MODEL_STRATEGY=disk \
    MODEL_DIR=/app/models \
    DATA_DIR=/app/data \
    MLFLOW_TRACKING_URI=http://mlflow:5000 \
    MODEL_REGISTRY_NAME=production-classifier \
    MODEL_STAGE=Production \
    LOG_LEVEL=INFO \
    PORT=8000

EXPOSE ${PORT}

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", \
     "uvicorn src.api.app:app \
      --host 0.0.0.0 \
      --port ${PORT} \
      --workers 2 \
      --log-level ${LOG_LEVEL,,} \
      --access-log \
      --no-use-colors"]
