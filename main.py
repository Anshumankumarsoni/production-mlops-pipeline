"""
main.py
────────
CLI entrypoint for the MLOps training pipeline.

Usage::

    # Train on synthetic data (default)
    python main.py

    # Train on a real CSV
    python main.py --data-source data/my_dataset.csv

    # Override hyperparameters
    python main.py --n-estimators 300 --max-depth 15

    # Skip Model Registry promotion (dev mode)
    python main.py --no-register
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from src.models.train import train
from src.utils.logger import configure_root_logger, get_logger

configure_root_logger()
logger = get_logger(__name__)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Build and parse the CLI argument parser.

    Args:
        argv: Argument list override (used in tests). Defaults to sys.argv[1:].

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        prog="mlops-train",
        description="Run the MLOps classification training pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-source", type=str, default=None, metavar="PATH",
        help="Path to input CSV. Omit to generate a synthetic dataset.",
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-split", type=int, default=5)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument(
        "--no-register", action="store_true", default=False,
        help="Skip MLflow Model Registry promotion.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    """Training pipeline entrypoint.

    Args:
        argv: CLI args override.

    Returns:
        Exit code — ``0`` on success, ``1`` on failure.
    """
    args = parse_args(argv)

    hyperparams = {
        "n_estimators": args.n_estimators,
        "min_samples_split": args.min_samples_split,
        "min_samples_leaf": args.min_samples_leaf,
    }
    if args.max_depth is not None:
        hyperparams["max_depth"] = args.max_depth

    logger.info("Starting training pipeline …")
    logger.info("  data_source = %s", args.data_source or "synthetic")
    logger.info("  hyperparams = %s", hyperparams)
    logger.info("  register    = %s", not args.no_register)

    try:
        model_path: Path = train(
            data_source=args.data_source,
            hyperparams=hyperparams,
            register_model=not args.no_register,
        )
        logger.info("Pipeline completed successfully.  Model → %s", model_path)
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("Training pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
