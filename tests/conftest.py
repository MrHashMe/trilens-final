import os
from pathlib import Path

import polars as pl
import pytest

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ.setdefault(_k, "1")

from trilens.data.schema import CANONICAL  # noqa: E402
from trilens.utils.config import Config, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # config paths are repository-relative

CFG = load_config()
HAS_DATA = (CFG.paths.processed / "windows.parquet").exists()
HAS_MINILM = (CFG.text.model_dir / "model.safetensors").exists()
HAS_MODERNBERT = (CFG.finetune.base_dir / "model.safetensors").exists()
HAS_BASE = HAS_MODERNBERT  # backward-compatible alias for ModernBERT comparator tests
HAS_RELEASE = (
    CFG.paths.checkpoints / "release" / "manifest.json"
).exists() and CFG.pipeline.thresholds_file.exists()

needs_data = pytest.mark.skipif(
    not HAS_DATA, reason="processed data absent (run `just install` and `just prepare`)"
)
needs_minilm = pytest.mark.skipif(
    not HAS_MINILM, reason="all-MiniLM-L6-v2 weights absent (run `just install-runtime`)"
)
needs_modernbert = pytest.mark.skipif(
    not HAS_MODERNBERT, reason="ModernBERT weights absent (run `just install`)"
)
needs_base = needs_modernbert
needs_release = pytest.mark.skipif(
    not (HAS_RELEASE and HAS_MINILM),
    reason="release checkpoints/thresholds or all-MiniLM-L6-v2 weights absent (run `just install-runtime`)",
)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return CFG


def rows(
    n: int,
    host: str = "192.168.1.10",
    t0: float = 1_600_000_000.0,
    step: float = 1.0,
    label: int | None = 0,
    family: str | None = "normal",
    **cols: object,
) -> pl.DataFrame:
    """Synthetic canonical rows: n TCP connections from `host`, `step` seconds apart."""
    base: dict[str, object] = {c: None for c in CANONICAL}
    base.update(
        uid=None,
        orig_h=host,
        orig_p=40000,
        resp_h="192.168.1.20",
        resp_p=80,
        proto="tcp",
        service="http",
        duration=0.5,
        orig_bytes=100,
        resp_bytes=2000,
        conn_state="SF",
        missed_bytes=0,
        orig_pkts=5,
        orig_ip_bytes=300,
        resp_pkts=6,
        resp_ip_bytes=2300,
        has_dns=False,
        has_ssl=False,
        has_http=True,
        http_method="GET",
        http_uri="/index.html",
        http_user_agent="Mozilla/5.0",
        http_status_code=200,
        http_request_body_len=0,
        http_response_body_len=1800,
        has_weird=False,
        label=label,
        family=family,
    )
    base.update(cols)
    data = [{**base, "ts": t0 + i * step, "orig_p": 40000 + i} for i in range(n)]
    return pl.DataFrame(data, schema=CANONICAL)
