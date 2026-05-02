"""
src/data/preprocess.py
──────────────────────
Preprocessing pipeline: imputation, scaling, and train/val/test splitting.
Returns sklearn-compatible transformers so the same pipeline is used at
inference time without data leakage.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
VAL_SIZE = float(os.getenv("VAL_SIZE", "0.1"))


def build_preprocessor() -> Pipeline:
    """Build a reusable sklearn preprocessing pipeline (imputer → scaler).

    Returns:
        Unfitted :class:`~sklearn.pipeline.Pipeline`.
    """
    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ],
        verbose=False,
    )
    logger.debug("Preprocessor pipeline constructed: %s", preprocessor.named_steps)
    return preprocessor


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series,
]:
    """Split arrays into stratified train, validation, and test subsets.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction reserved for the test set.
        val_size: Fraction of remaining data reserved for validation.
        random_state: Random seed.

    Returns:
        ``(X_train, X_val, X_test, y_train, y_val, y_test)``

    Raises:
        ValueError: If *test_size* or *val_size* are outside ``(0, 1)``.
    """
    if not (0 < test_size < 1):
        raise ValueError(f"test_size must be in (0, 1); got {test_size}")
    if not (0 < val_size < 1):
        raise ValueError(f"val_size must be in (0, 1); got {val_size}")

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size, stratify=y_tmp, random_state=random_state,
    )
    logger.info(
        "Data split — train: %d | val: %d | test: %d",
        len(X_train), len(X_val), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def fit_transform_train(preprocessor: Pipeline, X_train: pd.DataFrame) -> np.ndarray:
    """Fit preprocessor on training data and return transformed features.

    Args:
        preprocessor: Unfitted preprocessing pipeline.
        X_train: Raw training feature matrix.

    Returns:
        Transformed training features as :class:`~numpy.ndarray`.
    """
    logger.info("Fitting preprocessor on %d training samples …", len(X_train))
    X_train_t = preprocessor.fit_transform(X_train)
    logger.info("Preprocessing complete — output shape: %s", X_train_t.shape)
    return X_train_t


def transform_data(preprocessor: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply a fitted preprocessor to a dataset.

    Args:
        preprocessor: Fitted preprocessing pipeline.
        X: Raw feature matrix to transform.

    Returns:
        Transformed features as :class:`~numpy.ndarray`.
    """
    logger.debug("Transforming %d samples …", len(X))
    return preprocessor.transform(X)
