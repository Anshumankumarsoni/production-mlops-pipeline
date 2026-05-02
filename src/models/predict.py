"""
src/models/predict.py
──────────────────────
Inference module with two model-loading strategies:

  1. ``disk``     — loads the ``*.joblib`` artefact directly. Fast, no MLflow
                    server required. Used for local dev and unit tests.
  2. ``registry`` — loads the Production/Staging version from the MLflow Model
                    Registry. Used in staging / production deployments.

The module exposes a thread-safe :class:`ModelStore` singleton that caches
the loaded model in memory and refreshes it on demand.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)

MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MODEL_REGISTRY_NAME: str = os.getenv("MODEL_REGISTRY_NAME", "production-classifier")
MODEL_STAGE: str = os.getenv("MODEL_STAGE", "Staging")
MODEL_DIR: Path = Path(os.getenv("MODEL_DIR", "models"))


class ModelStore:
    """Thread-safe in-memory cache for the loaded inference model.

    Supports two loading strategies, selected at instantiation:
    - ``"disk"``     — loads latest ``*.joblib`` from :data:`MODEL_DIR`.
    - ``"registry"`` — loads from the MLflow Model Registry.
    """

    _instance: Optional["ModelStore"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, strategy: str = "disk") -> "ModelStore":
        with cls._lock:
            if cls._instance is None:
                obj = super().__new__(cls)
                obj._model: Optional[Any] = None
                obj._strategy: str = strategy
                obj._model_lock = threading.Lock()
                cls._instance = obj
        return cls._instance

    def load(
        self,
        model_path: Optional[Union[str, Path]] = None,
        model_stage: Optional[str] = None,
        force: bool = False,
    ) -> None:
        """Load (or reload) the model into memory.

        Args:
            model_path: Explicit ``.joblib`` path (disk strategy only).
            model_stage: MLflow model stage (registry strategy only).
            force: When True, forces a reload even if model is already cached.
        """
        with self._model_lock:
            if self._model is not None and not force:
                logger.debug("Model already loaded — skipping (use force=True to reload)")
                return
            if self._strategy == "registry":
                self._load_from_registry(stage=model_stage or MODEL_STAGE)
            else:
                self._load_from_disk(path=model_path)

    def _load_from_disk(self, path: Optional[Union[str, Path]] = None) -> None:
        if path is not None:
            model_path = Path(path)
        else:
            candidates = sorted(
                MODEL_DIR.glob("*.joblib"), key=lambda p: p.stat().st_mtime
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No *.joblib model files found in {MODEL_DIR}. "
                    "Run the training pipeline first."
                )
            model_path = candidates[-1]

        logger.info("Loading model from disk: %s", model_path)
        self._model = joblib.load(model_path)
        logger.info("Model loaded successfully (strategy=disk)")

    def _load_from_registry(self, stage: str) -> None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        model_uri = f"models:/{MODEL_REGISTRY_NAME}/{stage}"
        logger.info("Loading model from MLflow Registry: %s", model_uri)
        self._model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Model loaded successfully (strategy=registry, stage=%s)", stage)

    def predict(
        self,
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    ) -> np.ndarray:
        """Run inference on *data*.

        Args:
            data: Input features — DataFrame, single dict, or list of dicts.

        Returns:
            1-D NumPy array of predicted class labels.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded. Call ModelStore.load() first.")
        df = self._coerce_to_dataframe(data)
        predictions: np.ndarray = self._model.predict(df)
        logger.debug("Predicted %d samples", len(predictions))
        return predictions

    def predict_proba(
        self,
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    ) -> np.ndarray:
        """Return class probability estimates.

        Args:
            data: Input features.

        Returns:
            2-D NumPy array of shape ``(n_samples, n_classes)``.

        Raises:
            RuntimeError: If the model has not been loaded.
            AttributeError: If the model does not support ``predict_proba``.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded. Call ModelStore.load() first.")
        df = self._coerce_to_dataframe(data)

        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(df)
        if hasattr(self._model, "_model_impl"):
            inner = self._model._model_impl.sklearn_model
            if hasattr(inner, "predict_proba"):
                return inner.predict_proba(df)

        raise AttributeError("The loaded model does not expose predict_proba.")

    @property
    def is_loaded(self) -> bool:
        """True if a model is currently cached in memory."""
        return self._model is not None

    @staticmethod
    def _coerce_to_dataframe(
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
    ) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data
        if isinstance(data, dict):
            return pd.DataFrame([data])
        if isinstance(data, list):
            return pd.DataFrame(data)
        raise TypeError(
            f"Unsupported data type for prediction: {type(data).__name__}. "
            "Expected DataFrame, dict, or list of dicts."
        )


def get_model_store(strategy: str = "disk") -> ModelStore:
    """Return the :class:`ModelStore` singleton.

    Args:
        strategy: Loading strategy — ``"disk"`` or ``"registry"``.

    Returns:
        The application-wide :class:`ModelStore` instance.
    """
    return ModelStore(strategy=strategy)
