"""
airflow/dags/drift_detection_pipeline.py
─────────────────────────────────────────
Airflow DAG: drift_detection_pipeline

Runs daily. Compares a production sample against the training reference.
If drift is detected above DRIFT_THRESHOLD, triggers retrain_pipeline DAG.

Flow:
  load_reference → load_production_sample → detect_drift →
    [drift?]  → trigger_retrain
    [clean?]  → log_no_drift
              → end
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.utils.dates import days_ago

DEFAULT_ARGS: Dict[str, Any] = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "email": [os.getenv("ALERT_EMAIL", "mlops@example.com")],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
}

DATA_DIR = Path(os.getenv("DATA_DIR", "/opt/airflow/data"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "/opt/airflow/reports"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))


def task_load_reference(**context) -> str:
    """Load the training reference dataset and push CSV path to XCom.

    Returns:
        Absolute path to the saved reference CSV.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    from src.data.drift import load_reference_dataset

    ref_df = load_reference_dataset()
    path = str(DATA_DIR / "reference_for_drift.csv")
    ref_df.to_csv(path, index=False)
    context["ti"].xcom_push(key="reference_path", value=path)
    return path


def task_load_production_sample(**context) -> str:
    """Simulate loading a production batch sample.

    In production this would query a feature store or data warehouse.
    Here we add Gaussian noise to the reference data to simulate drift.

    Returns:
        Absolute path to the saved production sample CSV.
    """
    import sys
    import numpy as np
    sys.path.insert(0, "/opt/airflow")
    from src.utils.logger import get_logger

    log = get_logger("dag.drift.load_production")
    ref_path = context["ti"].xcom_pull(key="reference_path", task_ids="load_reference")
    ref_df = pd.read_csv(ref_path)

    rng = np.random.default_rng(seed=int(datetime.now().timestamp()) % 10000)
    sample_df = ref_df.sample(frac=0.2, random_state=42).copy()
    feature_cols = [c for c in sample_df.columns if c != "target"]
    sample_df[feature_cols] += rng.normal(0, 0.5, size=sample_df[feature_cols].shape)

    path = str(DATA_DIR / "production_sample.csv")
    sample_df.to_csv(path, index=False)
    log.info("Production sample saved: %d rows → %s", len(sample_df), path)
    context["ti"].xcom_push(key="production_path", value=path)
    return path


def task_detect_drift(**context) -> Dict[str, Any]:
    """Run Evidently drift detection and push results to XCom.

    Returns:
        Dict representation of the DriftResult.
    """
    import sys
    sys.path.insert(0, "/opt/airflow")
    import mlflow
    from src.data.drift import run_drift_detection
    from src.utils.logger import get_logger

    log = get_logger("dag.drift.detect")
    ref_path = context["ti"].xcom_pull(key="reference_path", task_ids="load_reference")
    cur_path = context["ti"].xcom_pull(key="production_path", task_ids="load_production_sample")

    reference_df = pd.read_csv(ref_path)
    current_df = pd.read_csv(cur_path)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    result = run_drift_detection(
        reference=reference_df,
        current=current_df,
        report_tag=f"drift_{context['ds_nodash']}",
        log_to_mlflow=True,
    )

    log.info("Drift result: %s", result)
    context["ti"].xcom_push(key="drift_result", value=json.dumps(result.to_dict()))
    return result.to_dict()


def task_branch_on_drift(**context) -> str:
    """Return task_id to execute based on whether drift was detected.

    Returns:
        ``"trigger_retrain"`` or ``"log_no_drift"``.
    """
    result_raw = context["ti"].xcom_pull(key="drift_result", task_ids="detect_drift")
    result = json.loads(result_raw)

    share_drifted = result.get("share_of_drifted_features", 0.0)
    dataset_drift = result.get("dataset_drift_detected", False)

    if dataset_drift or share_drifted >= DRIFT_THRESHOLD:
        return "trigger_retrain"
    return "log_no_drift"


def task_log_no_drift(**context) -> None:
    """Log a clean drift check to MLflow."""
    import sys
    sys.path.insert(0, "/opt/airflow")
    import mlflow
    from src.utils.logger import get_logger

    log = get_logger("dag.drift.no_drift")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    with mlflow.start_run(run_name=f"drift_check_{context['ds_nodash']}"):
        mlflow.set_tag("drift_status", "clean")
        mlflow.log_metric("drift_detected", 0)
    log.info("No drift detected — model is healthy.")


with DAG(
    dag_id="drift_detection_pipeline",
    description="Daily drift detection. Auto-triggers retraining on significant drift.",
    default_args=DEFAULT_ARGS,
    schedule_interval="@daily",
    start_date=days_ago(1),
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "drift", "monitoring"],
) as dag:

    load_reference = PythonOperator(
        task_id="load_reference",
        python_callable=task_load_reference,
    )

    load_production_sample = PythonOperator(
        task_id="load_production_sample",
        python_callable=task_load_production_sample,
    )

    detect_drift = PythonOperator(
        task_id="detect_drift",
        python_callable=task_detect_drift,
    )

    branch_on_drift = BranchPythonOperator(
        task_id="branch_on_drift",
        python_callable=task_branch_on_drift,
    )

    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="retrain_pipeline",
        wait_for_completion=False,
        conf={"triggered_by": "drift_detection"},
    )

    log_no_drift = PythonOperator(
        task_id="log_no_drift",
        python_callable=task_log_no_drift,
    )

    end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    (
        load_reference
        >> load_production_sample
        >> detect_drift
        >> branch_on_drift
        >> [trigger_retrain, log_no_drift]
        >> end
    )
