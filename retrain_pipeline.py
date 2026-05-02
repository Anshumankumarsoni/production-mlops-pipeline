"""
airflow/dags/retrain_pipeline.py
──────────────────────────────────
Airflow DAG: retrain_pipeline

Orchestrates the full retraining lifecycle on a weekly schedule:
  load_data → preprocess → train → evaluate → log_to_mlflow → notify

Each task is an isolated Python callable. XCom passes artefact paths
between tasks. The evaluate task enforces a minimum F1 gate — a degraded
model aborts the pipeline before promotion.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

from airflow import DAG
from airflow.operators.email import EmailOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

DEFAULT_ARGS: Dict[str, Any] = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "email": [os.getenv("ALERT_EMAIL", "mlops@example.com")],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}

DATA_SOURCE: str | None = os.getenv("AIRFLOW_DATA_SOURCE", None)
MODEL_DIR: str = os.getenv("MODEL_DIR", "/opt/airflow/models")
DATA_DIR: str = os.getenv("DATA_DIR", "/opt/airflow/data")
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "mlops-classification")
MIN_ACCEPTABLE_F1: float = float(os.getenv("MIN_ACCEPTABLE_F1", "0.80"))


def task_load_data(**context) -> str:
    """Load raw data and push CSV path to XCom.

    Returns:
        Absolute path to the raw data CSV.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    from src.data.loader import load_data
    from src.utils.logger import get_logger

    log = get_logger("dag.load_data")
    log.info("Loading data (source=%s) …", DATA_SOURCE)

    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    df = load_data(source=DATA_SOURCE)

    out_path = str(Path(DATA_DIR) / "raw_dataset.csv")
    df.to_csv(out_path, index=False)
    log.info("Raw data saved → %s  (%d rows)", out_path, len(df))

    context["ti"].xcom_push(key="raw_data_path", value=out_path)
    context["ti"].xcom_push(key="n_samples", value=len(df))
    return out_path


def task_preprocess(**context) -> Dict[str, int]:
    """Validate and preprocess raw dataset. Push split stats to XCom.

    Returns:
        Dict with train/val/test split sizes.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    import pandas as pd
    from src.data.loader import split_features_target
    from src.data.preprocess import split_data
    from src.utils.logger import get_logger

    log = get_logger("dag.preprocess")
    raw_path = context["ti"].xcom_pull(key="raw_data_path", task_ids="load_data")
    log.info("Preprocessing data from %s …", raw_path)

    df = pd.read_csv(raw_path)
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    split_info = {"train": len(X_train), "val": len(X_val), "test": len(X_test)}
    log.info("Split sizes: %s", split_info)
    context["ti"].xcom_push(key="split_info", value=json.dumps(split_info))
    return split_info


def task_train(**context) -> str:
    """Run training pipeline and push model path to XCom.

    Returns:
        Absolute path to the saved ``.joblib`` model file.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    import mlflow
    from src.models.train import train
    from src.utils.logger import get_logger

    log = get_logger("dag.train")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    log.info("Starting training run …")

    model_path = train(
        data_source=DATA_SOURCE,
        hyperparams={
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
        },
        register_model=True,
    )

    log.info("Model saved → %s", model_path)
    context["ti"].xcom_push(key="model_path", value=str(model_path))
    return str(model_path)


def task_evaluate(**context) -> Dict[str, float]:
    """Evaluate trained model. Abort if F1 < MIN_ACCEPTABLE_F1.

    Returns:
        Dict of evaluation metrics.

    Raises:
        ValueError: If test F1 is below the minimum threshold.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    import joblib
    from src.data.loader import load_data, split_features_target
    from src.data.preprocess import split_data
    from src.models.evaluate import compute_metrics
    from src.utils.logger import get_logger

    log = get_logger("dag.evaluate")
    model_path = context["ti"].xcom_pull(key="model_path", task_ids="train")
    log.info("Evaluating model at %s …", model_path)

    pipeline = joblib.load(model_path)
    df = load_data(source=DATA_SOURCE)
    X, y = split_features_target(df)
    _, _, X_test, _, _, y_test = split_data(X, y)

    metrics = compute_metrics(pipeline, X_test, y_test, prefix="dag_test")
    log.info("Evaluation metrics: %s", metrics)

    f1 = metrics.get("dag_test_f1", 0.0)
    if f1 < MIN_ACCEPTABLE_F1:
        raise ValueError(
            f"Model F1 score {f1:.4f} is below threshold {MIN_ACCEPTABLE_F1}. "
            "Aborting — will not promote degraded model."
        )

    context["ti"].xcom_push(key="metrics", value=json.dumps(metrics))
    return metrics


def task_log_to_mlflow(**context) -> None:
    """Log DAG-level metrics and tags to MLflow."""
    import sys
    sys.path.insert(0, "/opt/airflow")
    import mlflow
    from src.utils.logger import get_logger

    log = get_logger("dag.log_mlflow")
    metrics_raw = context["ti"].xcom_pull(key="metrics", task_ids="evaluate")
    metrics: Dict[str, float] = json.loads(metrics_raw)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=f"airflow_{context['run_id'][:8]}"):
        mlflow.set_tags({
            "source": "airflow",
            "dag_id": context["dag"].dag_id,
            "airflow_run_id": context["run_id"],
        })
        mlflow.log_metrics(metrics)
        log.info("DAG metrics logged to MLflow: %s", metrics)


with DAG(
    dag_id="retrain_pipeline",
    description="Weekly retraining: load → preprocess → train → evaluate → log → notify",
    default_args=DEFAULT_ARGS,
    schedule_interval="@weekly",
    start_date=days_ago(1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "training", "classification"],
    doc_md=__doc__,
) as dag:

    load_data_task = PythonOperator(task_id="load_data", python_callable=task_load_data)
    preprocess_task = PythonOperator(task_id="preprocess", python_callable=task_preprocess)
    train_task = PythonOperator(task_id="train", python_callable=task_train)
    evaluate_task = PythonOperator(task_id="evaluate", python_callable=task_evaluate)
    log_mlflow_task = PythonOperator(task_id="log_to_mlflow", python_callable=task_log_to_mlflow)

    notify_task = EmailOperator(
        task_id="notify_success",
        to=os.getenv("ALERT_EMAIL", "mlops@example.com"),
        subject="✅ retrain_pipeline succeeded — {{ ds }}",
        html_content="""
        <h3>Retraining pipeline completed successfully</h3>
        <ul>
          <li><b>DAG run ID:</b> {{ run_id }}</li>
          <li><b>Execution date:</b> {{ ds }}</li>
          <li><b>Model artefact:</b> {{ ti.xcom_pull(key='model_path', task_ids='train') }}</li>
        </ul>
        """,
    )

    (
        load_data_task
        >> preprocess_task
        >> train_task
        >> evaluate_task
        >> log_mlflow_task
        >> notify_task
    )
