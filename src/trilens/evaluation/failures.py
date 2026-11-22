"""Compatibility re-export for ``trilens.evaluation.failure_analysis``."""

from trilens.evaluation.failure_analysis import (
    CATEGORY_SPECS,
    FAILURE_COLUMNS,
    categorize_split_errors,
    classify_error_bucket,
    run_failure_taxonomy,
)

__all__ = [
    "CATEGORY_SPECS",
    "FAILURE_COLUMNS",
    "categorize_split_errors",
    "classify_error_bucket",
    "run_failure_taxonomy",
]
