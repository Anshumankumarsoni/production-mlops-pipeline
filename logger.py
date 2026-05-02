"""
src/utils/logger.py
────────────────────
Centralised structured logging configuration.
All modules import ``get_logger(__name__)`` to obtain a pre-configured logger.

Log level and format are controlled via the ``LOG_LEVEL`` environment variable
(default: ``INFO``).  The format makes logs parseable by Datadog, Loki, and
Cloud Logging.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
_LOG_FORMAT: str = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
)
_DATE_FORMAT: str = "%Y-%m-%dT%H:%M:%S"
_configured: bool = False


def configure_root_logger(level: Optional[str] = None) -> None:
    """Configure the root logger exactly once per process.

    Args:
        level: Log level string. Falls back to ``LOG_LEVEL`` env var.
    """
    global _configured  # noqa: PLW0603
    if _configured:
        return

    effective_level = (level or _LOG_LEVEL).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(effective_level)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))

    root = logging.getLogger()
    root.setLevel(effective_level)
    root.handlers.clear()
    root.addHandler(handler)

    for noisy in ("urllib3", "httpx", "httpcore", "mlflow", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a named logger with root configuration applied.

    Args:
        name: Logger name — pass ``__name__`` for per-module loggers.
        level: Optional override for this specific logger's level.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    configure_root_logger()
    logger = logging.getLogger(name)
    if level:
        logger.setLevel(level.upper())
    return logger
