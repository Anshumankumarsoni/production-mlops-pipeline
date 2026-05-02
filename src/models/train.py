"""
src/models/train.py
────────────────────
Model training pipeline with full MLflow experiment tracking.

Steps:
  1. Load raw data (CSV or synthetic)
  2. Split into train / val / test (stratified)
  3. Fit preprocessing pipeline on training split only (no leakage)
  4. Train RandomForestClassifier
  5. Evaluate on val + test splits (accuracy, F1, ROC-AUC, confusion matrix)
  6. Log everything to MLflow (params, metrics, artefacts, model signature)
  7. Persist unified inference pipeline to disk (preprocessor + classifier)
  8. Register best model in MLflow Model Registry → promote to Staging
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.loader import load_data, split_features_target
from src.data.preprocess import (
    build_preprocessor,
    fit_transform_train,
    split_data,
    transform_data,
)
from src.models.evaluate import compute_metrics, log_confusion_matrix
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ─── Environment-driven configuration ─────────────────────────────────────────

MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-classification")
MODEL_REGISTRY_NAME: str = os.getenv("MODEL_REGISTRY_NAME", "production-classifier")
MODEL_DIR: Path = Path(os.getenv("MODEL_DIR", "models"))
RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", "42"))

DEFAULT_HYPERPARAMS: Dict[str, Any] = {
    "n_estimators": int(os.getenv("RF_N_ESTIMATORS", "200")),
    "max_depth": int(os.getenv("RF_MAX_DEPTH", "10")) or None,
    "min_samples_split": int(os.getenv("RF_MIN_SAMPLES_SPLIT", "5")),
    "min_samples_leaf": int(os.getenv("RF_MIN_SAMPLES_LEAF", "2")),
    "class_weight": os.getenv("RF_CLASS_WEIGHT", "balanced"),
    "n_jobs": int(os.getenv("RF_N_JOBS", "-1")),
}


def train(
    data_source: Optional[str] = None,
    hyperparams: Optional[Dict[str, Any]] = None,
    register_model: bool = True,
) -> Path:
    """End-to-end training run tracked in MLflow.

    Args:
        data_source: Path to CSV file. ``None`` → synthetic dataset.
        hyperparams: Dict of RandomForest hyperparameters. Merged over defaults.
        register_model: When True, transitions model to Staging in Model Registry.

    Returns:
        Path to the serialised model artefact on disk.
    """
    params = {**DEFAULT_HYPERPARAMS, **(hyperparams or {})}

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run started  run_id=%s", run_id)

        # ── 1. Data ───────────────────────────────────────────────────────────
        df = load_data(source=data_source)
        X, y = split_features_target(df)

        mlflow.log_param("data_source", data_source or "synthetic")
        mlflow.log_param("n_samples", len(df))
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("n_classes", y.nunique())

        # ── 2. Split ──────────────────────────────────────────────────────────
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("val_size", len(X_val))
        mlflow.log_param("test_size", len(X_test))

        # ── 3. Preprocessing ──────────────────────────────────────────────────
        preprocessor = build_preprocessor()
        X_train_t = fit_transform_train(preprocessor, X_train)
        X_val_t = transform_data(preprocessor, X_val)
        X_test_t = transform_data(preprocessor, X_test)

        # ── 4. Train ──────────────────────────────────────────────────────────
        logger.info("Training RandomForestClassifier …")
        clf = RandomForestClassifier(random_state=RANDOM_STATE, **params)
        clf.fit(X_train_t, y_train)

        for key, val in params.items():
            mlflow.log_param(key, val)

        # ── 5. Evaluate ───────────────────────────────────────────────────────
        val_metrics = compute_metrics(clf, X_val_t, y_val, prefix="val")
        test_metrics = compute_metrics(clf, X_test_t, y_test, prefix="test")
        all_metrics = {**val_metrics, **test_metrics}
        mlflow.log_metrics(all_metrics)
        logger.info("Metrics: %s", all_metrics)

        log_confusion_matrix(clf, X_val_t, y_val, prefix="val")
        log_confusion_matrix(clf, X_test_t, y_test, prefix="test")

        # ── 6. Build unified inference pipeline ───────────────────────────────
        inference_pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("classifier", clf)]
        )

        # ── 7. Log model to MLflow ────────────────────────────────────────────
        signature = mlflow.models.infer_signature(X_train, clf.predict(X_train_t))
        mlflow.sklearn.log_model(
            sk_model=inference_pipeline,
            artifact_path="model",
            signature=signature,
            registered_model_name=MODEL_REGISTRY_NAME if register_model else None,
            input_example=X_train.iloc[:5],
        )

        # ── 8. Persist artefact to disk ───────────────────────────────────────
        model_path = _save_model(inference_pipeline, run_id)
        mlflow.log_artifact(str(model_path), artifact_path="disk_artifacts")

        # ── 9. Promote to Staging ─────────────────────────────────────────────
        if register_model:
            _promote_to_staging(run_id)

        logger.info("Training complete — artefact saved at %s", model_path)
        return model_path


def _save_model(pipeline: Pipeline, run_id: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"model_{run_id[:8]}.joblib"
    joblib.dump(pipeline, model_path)
    logger.info("Model serialised → %s", model_path)
    return model_path


def _promote_to_staging(run_id: str) -> None:
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
        matching = [v for v in versions if v.run_id == run_id]
        if not matching:
            logger.warning("No model version found for run_id=%s", run_id)
            return
        version_number = matching[-1].version
        client.transition_model_version_stage(
            name=MODEL_REGISTRY_NAME,
            version=version_number,
            stage="Staging",
            archive_existing_versions=False,
        )
        logger.info("Model '%s' v%s → Staging", MODEL_REGISTRY_NAME, version_number)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to promote model to Staging: %s", exc)
