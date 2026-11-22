"""Provenance stamp written into every output file: code version, config hash, library versions, machine."""

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from loguru import logger
from pydantic import Field

from trilens.utils.config import Config, StrictModel, config_hash


def git_sha() -> str:
    """Current commit (with a ``-dirty`` suffix for uncommitted changes), or ``unknown`` outside a git checkout."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10).stdout.strip()
        # Code and config only (untracked files included); run artefacts such as thresholds.json do not count.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "pyproject.toml", "uv.lock",
                                ":(exclude)configs/thresholds.json"], capture_output=True, text=True, check=True,
                               timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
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
        "git_sha": git_sha(), "config_hash": config_hash(cfg), "seed": cfg.seed,
        "python": platform.python_version(), "platform": f"{platform.system()}-{platform.machine()}",
        "libs": {name: version(name) for name in libs}, "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **extra,
    }


def write_json(path: Path, body: object) -> None:
    """Write pretty JSON with a trailing newline (outputs are committed evidence, so keep diffs readable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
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
