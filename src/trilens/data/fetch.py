"""Download every pinned artefact over plain HTTPS and verify sha256 (the only network use in TriLens)."""

import hashlib
import json
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from loguru import logger
from pydantic import Field

from trilens.utils.config import StrictModel

_USER_AGENT = "trilens-fetch/1.4 (+course project; contact via repository)"
_CHUNK = 1 << 20


class PinnedFile(StrictModel):
    """One downloadable file with its expected digest."""

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._\-]+$")
    url: str = Field(pattern=r"^https://")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PinnedGroup(StrictModel):
    """A set of files that land in one directory under one licence."""

    dest: Path
    licence: str
    source: str
    files: list[PinnedFile] = Field(min_length=1)


class Manifest(StrictModel):
    """configs/artifacts.toml."""

    groups: dict[str, PinnedGroup]


def load_manifest(path: Path = Path("configs/artifacts.toml")) -> Manifest:
    """Read and validate the pinned-artefact manifest."""
    with path.open("rb") as fh:
        return Manifest.model_validate_json(json.dumps(tomllib.load(fh)))


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file, streamed."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _download(url: str, dest: Path, expected: str, retries: int = 4) -> None:
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            digest = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
                while chunk := resp.read(_CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != expected:
                part.unlink(missing_ok=True)
                raise ValueError(f"sha256 mismatch for {dest.name}: got {digest.hexdigest()}")
            part.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            wait = 2**attempt
            logger.bind(file=dest.name, attempt=attempt).warning("download failed, retrying", error=str(exc))
            if attempt == retries:
                raise
            time.sleep(wait)


def fetch_all(
    manifest: Manifest,
    only: list[str] | None = None,
    *,
    continue_on_error: bool = False,
) -> dict[str, int]:
    """Ensure every pinned file exists locally with the right digest.

    Args:
        manifest: Validated manifest.
        only: Optional subset of group keys.
        continue_on_error: When True, log download errors per group and continue fetching remaining
            groups before raising a summary RuntimeError if any group failed.

    Returns:
        Count of files downloaded per group (0 when everything was already present).
    """
    if only:
        unknown = [k for k in only if k not in manifest.groups]
        if unknown:
            raise ValueError(f"unknown manifest group(s): {unknown}; available: {sorted(manifest.groups)}")
    done: dict[str, int] = {}
    failed: dict[str, str] = {}
    for key, group in manifest.groups.items():
        if only and key not in only:
            continue
        group.dest.mkdir(parents=True, exist_ok=True)
        done[key] = 0
        try:
            for f in group.files:
                target = group.dest / f.name
                if target.exists() and sha256_file(target) == f.sha256:
                    continue
                logger.bind(group=key, file=f.name).info("downloading", url=f.url)
                _download(f.url, target, f.sha256)
                done[key] += 1
            logger.bind(group=key).info(
                "verified", files=len(group.files), downloaded=done[key], licence=group.licence
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            failed[key] = f"{type(exc).__name__}: {exc}"
            logger.bind(group=key, error=failed[key]).error("group fetch failed; continuing")
    if failed:
        summary = "; ".join(f"{k}: {v}" for k, v in failed.items())
        raise RuntimeError(f"fetch failed for {len(failed)} group(s): {summary}")
    return done
