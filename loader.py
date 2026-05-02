"""
src/data/loader.py
──────────────────
Responsible for loading raw data from disk or generating synthetic datasets.
Supports CSV ingestion and scikit-learn synthetic generation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.utils.logger import get_logger

logger = get_logger(__name__)

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))


def load_data(
    source: Optional[str] = None,
    n_samples: int = 5_000,
    n_features: int = 20,
    n_informative: int = 10,
    n_classes: int = 2,
) -> pd.DataFrame:
    """Load data from a CSV file or generate a synthetic classification dataset.

    Args:
        source: Path to a CSV file. When ``None`` a synthetic dataset is generated.
        n_samples: Number of samples to generate (synthetic only).
        n_features: Total number of features (synthetic only).
        n_informative: Number of informative features (synthetic only).
        n_classes: Number of target classes (synthetic only).

    Returns:
        DataFrame with feature columns and a ``target`` column.

    Raises:
        FileNotFoundError: If *source* is given but the file does not exist.
        ValueError: If *source* file is empty.
    """
    if source is not None:
        return _load_from_csv(Path(source))
    return _generate_synthetic(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_classes=n_classes,
    )


def _load_from_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    logger.info("Loading data from %s", path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Loaded DataFrame from {path} is empty.")
    logger.info("Loaded %d rows × %d cols from %s", *df.shape, path)
    return df


def _generate_synthetic(
    n_samples: int,
    n_features: int,
    n_informative: int,
    n_classes: int,
) -> pd.DataFrame:
    logger.info(
        "Generating synthetic dataset: %d samples, %d features, %d classes",
        n_samples, n_features, n_classes,
    )
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=max(0, n_features - n_informative - 2),
        n_classes=n_classes,
        random_state=RANDOM_STATE,
    )
    feature_cols = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_cols)
    df["target"] = y.astype(np.int32)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "synthetic_dataset.csv"
    df.to_csv(out_path, index=False)
    logger.info("Synthetic dataset saved → %s", out_path)
    return df


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "target",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix and target vector from a DataFrame.

    Args:
        df: Input DataFrame containing both features and target.
        target_col: Name of the target column.

    Returns:
        Tuple ``(X, y)``.

    Raises:
        KeyError: If *target_col* is not present in *df*.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    logger.debug("Feature shape: %s  |  Target shape: %s", X.shape, y.shape)
    return X, y
