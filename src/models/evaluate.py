"""
src/models/evaluate.py
───────────────────────
Evaluation utilities for classification models.

Computes accuracy, precision, recall, F1, ROC-AUC and optionally renders a
confusion matrix as a PNG artefact ready for MLflow logging.
"""

from __future__ import annotations

import io
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe in containers
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(
    model: Pipeline,
    X: np.ndarray,
    y_true: "np.ndarray | pd.Series",
    prefix: str = "val",
    average: str = "weighted",
) -> Dict[str, float]:
    """Compute a standard set of classification metrics.

    Args:
        model: Fitted sklearn estimator or Pipeline.
        X: Pre-processed feature matrix.
        y_true: Ground-truth labels aligned with *X*.
        prefix: Metric name prefix (e.g. ``"val"`` → ``"val_accuracy"``).
        average: Averaging strategy for precision/recall/F1.

    Returns:
        Dict mapping ``{prefix}_{metric_name}`` → float value.
    """
    y_pred = model.predict(X)

    metrics: Dict[str, float] = {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        f"{prefix}_recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        f"{prefix}_f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X)
            if y_prob.shape[1] == 2:
                metrics[f"{prefix}_roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                metrics[f"{prefix}_roc_auc"] = roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average=average
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ROC-AUC computation failed: %s", exc)

    report = classification_report(y_true, y_pred, zero_division=0)
    logger.info("\n%s classification report:\n%s", prefix.upper(), report)
    return metrics


def log_confusion_matrix(
    model: Pipeline,
    X: np.ndarray,
    y_true: "np.ndarray | pd.Series",
    prefix: str = "val",
    mlflow_artifact_path: str = "plots",
) -> None:
    """Render a confusion matrix and log it to MLflow as a PNG artefact.

    Must be called inside an active MLflow run.

    Args:
        model: Fitted sklearn estimator or Pipeline.
        X: Pre-processed feature matrix.
        y_true: Ground-truth labels.
        prefix: Used in the saved filename.
        mlflow_artifact_path: Subfolder inside the MLflow artefact store.
    """
    y_pred = model.predict(X)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, colorbar=False, cmap="Blues",
    )
    ax.set_title(f"Confusion Matrix — {prefix.upper()}")
    plt.tight_layout()

    try:
        mlflow.log_figure(fig, f"{mlflow_artifact_path}/{prefix}_confusion_matrix.png")
        logger.info("Confusion matrix logged to MLflow.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not log confusion matrix to MLflow: %s", exc)
    finally:
        plt.close(fig)


def evaluate_from_registry(
    model_name: str,
    model_stage: str,
    X: np.ndarray,
    y_true: "np.ndarray | pd.Series",
    tracking_uri: str = "mlruns",
) -> Dict[str, float]:
    """Load a registered model from MLflow and evaluate it.

    Args:
        model_name: Registered model name in the MLflow Model Registry.
        model_stage: Stage to load (``"Staging"``, ``"Production"``).
        X: Raw feature matrix — the Pipeline handles preprocessing.
        y_true: Ground-truth labels.
        tracking_uri: MLflow tracking URI.

    Returns:
        Dict of evaluation metrics with ``"registry_"`` prefix.
    """
    import mlflow.pyfunc

    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{model_name}/{model_stage}"
    logger.info("Loading model from registry: %s", model_uri)

    model = mlflow.pyfunc.load_model(model_uri)
    y_pred = model.predict(X)

    metrics: Dict[str, float] = {
        "registry_accuracy": accuracy_score(y_true, y_pred),
        "registry_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    logger.info("Registry model metrics: %s", metrics)
    return metrics
