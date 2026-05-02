"""
src/api/app.py
───────────────
Production-grade FastAPI application for model serving.

Endpoints:
  GET  /health          — liveness probe
  GET  /ready           — readiness probe (checks model is loaded)
  GET  /metrics         — Prometheus text-format metrics
  POST /predict         — single / batch class prediction
  POST /predict_proba   — single / batch probability estimates

Middleware:
  - Request latency tracking (logged + exposed via /metrics)
  - Correlation-ID injection for distributed tracing
  - Global exception handler → structured JSON errors
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, model_validator

DASHBOARD_PATH = Path(__file__).parent.parent.parent / "dashboard.html"

from src.models.predict import ModelStore, get_model_store
from src.utils.logger import get_logger
from src.utils.metrics import MetricsRegistry

logger = get_logger(__name__)

MODEL_STRATEGY: str = os.getenv("MODEL_STRATEGY", "disk")
APP_ENV: str = os.getenv("APP_ENV", "production")

metrics = MetricsRegistry()


# ─── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; release resources on shutdown."""
    logger.info("Starting up — loading model (strategy=%s) …", MODEL_STRATEGY)
    store: ModelStore = get_model_store(strategy=MODEL_STRATEGY)
    try:
        store.load()
        app.state.model_store = store
        logger.info("Model loaded and ready to serve.")
    except Exception as exc:
        logger.error("Failed to load model on startup: %s", exc)
        app.state.model_store = store  # allow startup; readiness probe reports unhealthy
    yield
    logger.info("Shutting down API server.")


# ─── Application factory ──────────────────────────────────────────────────────


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application.

    Returns:
        Configured :class:`~fastapi.FastAPI` instance.
    """
    app = FastAPI(
        title="MLOps Model Serving API",
        description="Production classifier endpoint with MLflow-backed model loading.",
        version="1.0.0",
        docs_url="/docs" if APP_ENV != "production" else None,
        redoc_url="/redoc" if APP_ENV != "production" else None,
        lifespan=lifespan,
    )

    allowed_origins = os.getenv("CORS_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    _register_middleware(app)
    _register_routes(app)
    return app


# ─── Schemas ──────────────────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    """Request body for /predict and /predict_proba."""

    instances: List[Dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of feature dicts. Each dict maps feature name → value.",
        examples=[[{"feature_0": 0.5, "feature_1": -1.2}]],
    )

    @model_validator(mode="after")
    def validate_instances_not_empty(self) -> "PredictRequest":
        if not self.instances:
            raise ValueError("'instances' must contain at least one record.")
        return self


class PredictionResponse(BaseModel):
    """Response body for /predict."""
    predictions: List[int] = Field(..., description="Predicted class labels.")
    model: str = Field(..., description="Model loading strategy used.")
    request_id: str = Field(..., description="Correlation ID for tracing.")
    latency_ms: float = Field(..., description="Server-side inference latency (ms).")


class ProbaResponse(BaseModel):
    """Response body for /predict_proba."""
    probabilities: List[List[float]] = Field(
        ..., description="Per-class probability estimates, shape (n_samples, n_classes)."
    )
    model: str
    request_id: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    env: str


class ReadinessResponse(BaseModel):
    ready: bool
    model_loaded: bool
    strategy: str


# ─── Middleware ────────────────────────────────────────────────────────────────


def _register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def latency_and_correlation(request: Request, call_next):
        """Inject correlation ID + measure + log request latency."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        start = time.perf_counter()

        response: Response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Latency-Ms"] = f"{elapsed_ms:.2f}"

        metrics.record_request(
            path=request.url.path,
            method=request.method,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
        )

        logger.info(
            "request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
            request_id, request.method, request.url.path,
            response.status_code, elapsed_ms,
        )
        return response


# ─── Routes ───────────────────────────────────────────────────────────────────


def _register_routes(app: FastAPI) -> None:

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        """Liveness probe — returns 200 as long as the process is running."""
        return HealthResponse(status="ok", env=APP_ENV)

    @app.get("/ready", response_model=ReadinessResponse, tags=["ops"])
    async def ready(request: Request) -> JSONResponse:
        """Readiness probe — returns 200 only when model is loaded."""
        store: ModelStore = request.app.state.model_store
        loaded = store.is_loaded
        return JSONResponse(
            status_code=status.HTTP_200_OK if loaded else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ReadinessResponse(
                ready=loaded, model_loaded=loaded, strategy=MODEL_STRATEGY,
            ).model_dump(),
        )

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        """Prometheus text-format metrics — scraped by Prometheus server."""
        return PlainTextResponse(content=metrics.render(), media_type="text/plain")

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["inference"],
    )
    async def predict(payload: PredictRequest, request: Request) -> PredictionResponse:
        """Run batch class-label prediction.

        Accepts 1–N feature records. The preprocessing step is embedded inside
        the model pipeline — pass raw feature values directly.
        """
        store: ModelStore = request.app.state.model_store
        request_id: str = getattr(request.state, "request_id", str(uuid.uuid4()))

        t0 = time.perf_counter()
        try:
            preds = store.predict(payload.instances)
        except RuntimeError as exc:
            logger.error("request_id=%s predict error: %s", request_id, exc)
            metrics.record_error(path="/predict")
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("request_id=%s unexpected error: %s", request_id, exc)
            metrics.record_error(path="/predict")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal inference error.",
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "request_id=%s /predict n=%d latency_ms=%.2f",
            request_id, len(preds), latency_ms,
        )
        return PredictionResponse(
            predictions=[int(p) for p in preds],
            model=MODEL_STRATEGY,
            request_id=request_id,
            latency_ms=round(latency_ms, 3),
        )

    @app.post(
        "/predict_proba",
        response_model=ProbaResponse,
        status_code=status.HTTP_200_OK,
        tags=["inference"],
    )
    async def predict_proba(payload: PredictRequest, request: Request) -> ProbaResponse:
        """Return per-class probability estimates for each input record."""
        store: ModelStore = request.app.state.model_store
        request_id: str = getattr(request.state, "request_id", str(uuid.uuid4()))

        t0 = time.perf_counter()
        try:
            proba = store.predict_proba(payload.instances)
        except (RuntimeError, AttributeError) as exc:
            logger.error("request_id=%s predict_proba error: %s", request_id, exc)
            metrics.record_error(path="/predict_proba")
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("request_id=%s unexpected error: %s", request_id, exc)
            metrics.record_error(path="/predict_proba")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal inference error.",
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        return ProbaResponse(
            probabilities=proba.tolist(),
            model=MODEL_STRATEGY,
            request_id=request_id,
            latency_ms=round(latency_ms, 3),
        )

    @app.get("/", include_in_schema=False)
    async def dashboard():
        """Serve the interactive dashboard."""
        if DASHBOARD_PATH.exists():
            return FileResponse(str(DASHBOARD_PATH), media_type="text/html")
        return JSONResponse({"message": "MLOps API is running", "docs": "/docs"})

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected error occurred.", "type": type(exc).__name__},
        )


app = create_app()
