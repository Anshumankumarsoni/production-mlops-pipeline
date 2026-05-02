"""
src/data/drift.py
──────────────────
Data drift detection using Evidently AI.

Compares a reference dataset (training distribution) against a current
production dataset to detect feature distribution drift, target drift,
and data quality issues.

CLI usage::

    python -m src.data.drift \
        --reference data/synthetic_dataset.csv \
        --current   data/production_sample.csv \
        --output-dir reports/ \
        --mlflow

Programmatic usage::

    from src.data.drift import run_drift_detection
    result = run_drift_detection(reference_df, current_df)
    if result.dataset_drift_detected:
        trigger_retraining()
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "reports"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))
TARGET_COL = os.getenv("TARGET_COL", "target")


@dataclass
class DriftResult:
    """Structured result from a drift detection run.

    Attributes:
        dataset_drift_detected: True if overall dataset has drifted.
        share_of_drifted_features: Proportion of features that drifted (0–1).
        drifted_features: Feature names where drift was detected.
        drift_by_feature: Per-feature drift scores.
        report_html_path: Path to the saved HTML report.
        report_json_path: Path to the saved JSON summary.
    """

    dataset_drift_detected: bool
    share_of_drifted_features: float
    drifted_features: List[str] = field(default_factory=list)
    drift_by_feature: Dict[str, float] = field(default_factory=dict)
    report_html_path: Optional[str] = None
    report_json_path: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to plain dict."""
        return asdict(self)

    def __str__(self) -> str:
        status = "⚠️  DRIFT DETECTED" if self.dataset_drift_detected else "✅ No drift"
        return (
            f"{status} | drifted={self.share_of_drifted_features:.1%} of features "
            f"| features={self.drifted_features}"
        )


def run_drift_detection(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target_col: str = TARGET_COL,
    report_tag: str = "drift",
    log_to_mlflow: bool = False,
) -> DriftResult:
    """Compare *current* data against the *reference* distribution.

    Runs Evidently DataDriftPreset, DataQualityPreset, and optionally
    TargetDriftPreset. Saves HTML + JSON artefacts.

    Args:
        reference: Training-time reference dataset.
        current: Current production batch to evaluate.
        target_col: Name of the target/label column.
        report_tag: Tag used in output filenames.
        log_to_mlflow: When True, logs metrics and artefacts to active MLflow run.

    Returns:
        :class:`DriftResult` with detection flags and feature-level details.

    Raises:
        ImportError: If ``evidently`` is not installed.
        ValueError: If reference and current have incompatible schemas.
    """
    try:
        from evidently import ColumnMapping
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.report import Report
    except ImportError as exc:
        raise ImportError(
            "evidently is required. Install with: pip install evidently"
        ) from exc

    _validate_schemas(reference, current)

    feature_cols = [c for c in reference.columns if c != target_col]
    column_mapping = ColumnMapping(
        target=target_col if target_col in reference.columns else None,
        numerical_features=[
            c for c in feature_cols if pd.api.types.is_numeric_dtype(reference[c])
        ],
        categorical_features=[
            c for c in feature_cols if not pd.api.types.is_numeric_dtype(reference[c])
        ],
    )

    logger.info(
        "Running drift detection: ref=%d rows, current=%d rows, features=%d",
        len(reference), len(current), len(feature_cols),
    )

    presets = [DataDriftPreset(), DataQualityPreset()]
    if target_col in reference.columns and target_col in current.columns:
        try:
            from evidently.metric_preset import TargetDriftPreset
            presets.append(TargetDriftPreset())
        except ImportError:
            logger.warning("TargetDriftPreset not available in this Evidently version.")

    report = Report(metrics=presets)
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=column_mapping,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORTS_DIR / f"{report_tag}_report.html"
    json_path = REPORTS_DIR / f"{report_tag}_summary.json"

    report.save_html(str(html_path))
    result_dict = report.as_dict()
    json_path.write_text(json.dumps(result_dict, indent=2, default=str))
    logger.info("Drift report saved → %s", html_path)
    logger.info("Drift summary saved → %s", json_path)

    drift_result = _parse_drift_result(result_dict, html_path, json_path)
    logger.info("Drift result: %s", drift_result)

    if log_to_mlflow:
        _log_to_mlflow(drift_result, html_path, json_path)

    return drift_result


def load_reference_dataset(path: Optional[str] = None) -> pd.DataFrame:
    """Load the reference (training) dataset for drift comparison.

    Args:
        path: Path to CSV. Falls back to ``DATA_DIR/synthetic_dataset.csv``.

    Returns:
        Reference DataFrame.

    Raises:
        FileNotFoundError: If no reference file can be located.
    """
    if path:
        ref_path = Path(path)
    else:
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        ref_path = data_dir / "synthetic_dataset.csv"

    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference dataset not found at {ref_path}. "
            "Run the training pipeline first."
        )
    df = pd.read_csv(ref_path)
    logger.info("Reference dataset loaded: %d rows from %s", len(df), ref_path)
    return df


def _validate_schemas(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    ref_cols = set(reference.columns) - {TARGET_COL}
    cur_cols = set(current.columns) - {TARGET_COL}
    missing = ref_cols - cur_cols
    extra = cur_cols - ref_cols
    if missing:
        raise ValueError(
            f"Current dataset is missing feature columns present in reference: {missing}"
        )
    if extra:
        logger.warning("Current has extra columns not in reference (ignored): %s", extra)


def _parse_drift_result(
    result_dict: dict,
    html_path: Path,
    json_path: Path,
) -> DriftResult:
    dataset_drift = False
    share_drifted = 0.0
    drifted_features: List[str] = []
    drift_by_feature: Dict[str, float] = {}

    try:
        for metric in result_dict.get("metrics", []):
            result = metric.get("result", {})
            if "dataset_drift" in result:
                dataset_drift = result["dataset_drift"]
                share_drifted = result.get("share_of_drifted_columns", 0.0)
            if "drift_by_columns" in result:
                for col, col_result in result["drift_by_columns"].items():
                    score = col_result.get("drift_score", 0.0)
                    drift_by_feature[col] = score
                    if col_result.get("drift_detected", False):
                        drifted_features.append(col)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not fully parse Evidently result: %s", exc)

    return DriftResult(
        dataset_drift_detected=dataset_drift,
        share_of_drifted_features=share_drifted,
        drifted_features=sorted(drifted_features),
        drift_by_feature=drift_by_feature,
        report_html_path=str(html_path),
        report_json_path=str(json_path),
    )


def _log_to_mlflow(result: DriftResult, html_path: Path, json_path: Path) -> None:
    try:
        import mlflow
        mlflow.log_metric("drift_share_of_drifted_features", result.share_of_drifted_features)
        mlflow.log_metric("drift_dataset_detected", int(result.dataset_drift_detected))
        mlflow.log_metric("drift_n_drifted_features", len(result.drifted_features))
        for feature, score in result.drift_by_feature.items():
            mlflow.log_metric(f"drift_{feature}", score)
        mlflow.log_artifact(str(html_path), artifact_path="drift_reports")
        mlflow.log_artifact(str(json_path), artifact_path="drift_reports")
        logger.info("Drift metrics and artefacts logged to MLflow.")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to log drift results to MLflow: %s", exc)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently data drift detection.")
    parser.add_argument("--reference", required=True, help="Path to reference CSV.")
    parser.add_argument("--current", required=True, help="Path to current/production CSV.")
    parser.add_argument("--output-dir", default="reports", help="Report output directory.")
    parser.add_argument("--tag", default="drift", help="Tag prefix for output filenames.")
    parser.add_argument("--mlflow", action="store_true", help="Log results to MLflow.")
    args = parser.parse_args()

    global REPORTS_DIR
    REPORTS_DIR = Path(args.output_dir)

    reference_df = pd.read_csv(args.reference)
    current_df = pd.read_csv(args.current)

    result = run_drift_detection(
        reference=reference_df,
        current=current_df,
        report_tag=args.tag,
        log_to_mlflow=args.mlflow,
    )
    print(result)


if __name__ == "__main__":
    _cli()
