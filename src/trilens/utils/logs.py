"""Loguru setup: stderr plus a rotating file under logs/, with stdlib logging routed into loguru."""

import logging
import sys
from pathlib import Path

from loguru import logger

_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <7}</level> | "
    "<cyan>{name}</cyan>:<cyan>{line}</cyan> | {message} | {extra}"
)


class _InterceptHandler(logging.Handler):
    """Forward stdlib logging records (transformers, huggingface_hub, peft) to loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """Re-emit one stdlib record through loguru at the same level."""
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.opt(depth=6, exception=record.exc_info).log(level, record.getMessage())


def setup_logging(log_dir: Path, run_name: str, level: str = "INFO") -> None:
    """Configure loguru sinks once per process.

    Args:
        log_dir: Directory for the rotating log file (created if missing).
        run_name: Stem of the log file, e.g. ``train_scratch``.
        level: Minimum level for both sinks.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=level, format=_FORMAT, colorize=None)
    logger.add(
        log_dir / f"{run_name}.log",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <7} | {name}:{line} | {message} | {extra}",
        rotation="10 MB",
        retention=5,
        encoding="utf-8",
    )
    logging.basicConfig(handlers=[_InterceptHandler()], level=logging.WARNING, force=True)
    logger.bind(run=run_name).info("logging configured", log_file=str(log_dir / f"{run_name}.log"))
