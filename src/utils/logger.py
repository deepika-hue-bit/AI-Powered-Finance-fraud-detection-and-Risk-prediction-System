"""Centralized logging configuration."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def get_logger(
    name: str = "finance_fraud",
    log_dir: str | Path = "src/logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Create or reuse a logger that writes to console and a dated log file.

    Args:
        name: Logger name.
        log_dir: Directory where log files are stored.
        level: Logging level.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log_file = log_path / f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)s [%(name)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    # Avoid Windows console encoding crashes on non-ASCII log messages.
    if hasattr(stream_handler.stream, "reconfigure"):
        try:
            stream_handler.stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    logger.debug("Logger initialized. Log file: %s", log_file)
    return logger


def get_optional_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    """Return the provided logger or the default project logger."""
    return logger if logger is not None else get_logger()
