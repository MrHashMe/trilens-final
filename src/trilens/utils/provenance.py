"""Provenance stamp written into every output file: code version, config hash, library versions, machine."""

import json
import math
import os
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from loguru import logger
from pydantic import Field

from trilens.utils.config import Config, StrictModel, config_hash


def _sanitize_json(obj: object) -> object:
    """Recursively replace non-finite floats (NaN/Inf) with ``None`` for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    # Handle numpy scalar floats cleanly without importing numpy at module top-level
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (bytes, bytearray)):
        try:
            val = obj.item()
            if isinstance(val, float) and not math.isfinite(val):
                return None
            return val
        except Exception:
            return obj
    return obj


def git_sha() -> str:
    """Current commit (with a ``-dirty`` suffix for uncommitted changes), or ``unknown`` outside a git checkout."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        # Code and config only (untracked files included); run artefacts such as thresholds.json do not count.
        dirty = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "src",
                "configs",
                "pyproject.toml",
                "uv.lock",
                ":(exclude)configs/thresholds.json",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except OSError, subprocess.SubprocessError:
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def is_working_tree_clean(root: Path | None = None) -> tuple[bool, str]:
    """Return ``(True, '')`` iff ``git status --porcelain`` is completely empty (strict final-unseal guard)."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"git status failed: {exc}"
    return (out == ""), out


def stamp(cfg: Config, **extra: object) -> dict[str, object]:
    """Provenance dict for an output: git sha, config hash, seed, versions, platform, UTC time, plus ``extra``."""
    libs = ("torch", "transformers", "peft", "polars", "scikit-learn", "numpy", "pydantic")
    return {
        "git_sha": git_sha(),
        "config_hash": config_hash(cfg),
        "seed": cfg.seed,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "libs": {name: version(name) for name in libs},
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
    }


def write_text_atomic(path: Path, payload: str) -> None:
    """Atomically write UTF-8 LF text via a sibling temporary file and ``os.replace`` (with Windows retry)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
        for attempt in range(4):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 3:
                    # Fallback if a concurrent reader briefly locks the destination on Windows.
                    path.write_text(payload, encoding="utf-8", newline="\n")
                    tmp_path.unlink(missing_ok=True)
                    break
                time.sleep(0.01 * (attempt + 1))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_json(path: Path, body: object) -> None:
    """Atomically write strict RFC 8259 pretty JSON with trailing newline (non-finite floats sanitized to ``null``)."""
    clean = _sanitize_json(body)
    payload = json.dumps(clean, indent=1, default=str, allow_nan=False) + "\n"
    write_text_atomic(path, payload)
    logger.bind(path=path.as_posix()).info("json written")


class ReleaseFile(StrictModel):
    """One released file, relative to checkpoints/release/, with its sha256."""

    file: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReleaseEntry(StrictModel):
    """The checkpoint selected on validation for one model, with the code and config that produced it."""

    selected_from: str
    files: list[ReleaseFile] = Field(min_length=1)
    validation: dict[str, float]
    git_sha: str
    config_hash: str


class ReleaseManifest(StrictModel):
    """checkpoints/release/manifest.json: what `just train` released and `just evaluate` / `just demo` load."""

    tier1: ReleaseEntry | None = None
    conn: ReleaseEntry | None = None
    image: ReleaseEntry | None = None
    text: ReleaseEntry | None = None
    fusion: ReleaseEntry | None = None
