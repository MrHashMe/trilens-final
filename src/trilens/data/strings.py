"""Labelled string set for the text view: benign/malicious DNS names, HTTP paths and user agents from six sources.

Strings carry the same ``[dns]``/``[uri]``/``[ua]`` prefixes the window builder puts on Zeek strings. Splits are
value-disjoint; DGA test families never appear in train/val (every 4th UMUDGA family, sorted, is test-only).
"""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import polars as pl
from loguru import logger

from trilens.utils.config import StringsConfig

UA_TOOL_CATEGORIES = {
    "malware", "c2", "exploitation tool", "exploitation", "exploit", "vulnerability scanner", "credential access",
    "reconnaissance",
}
# Default user agents of scanners seen in TON_IoT-era attacks (from each tool's own source, see docs/data_card.md).
UA_TOOL_DEFAULTS = (
    "sqlmap/1.4.7#stable (http://sqlmap.org)",
    "Mozilla/5.0 (compatible; Nmap Scripting Engine; https://nmap.org/book/nse.html)",
    "masscan/1.0 (https://github.com/robertdavidgraham/masscan)",
)


def string_id(text: str) -> str:
    """Stable ledger id of a string item."""
    return "str:" + hashlib.sha1(text.encode()).hexdigest()[:16]


def _rows_tranco(d: Path) -> list[tuple[str, int, str, str]]:
    with next(d.glob("*.csv")).open(encoding="utf-8") as fh:
        return [(f"[dns] {r[1].strip().lower()}", 0, "tranco", "tranco") for r in csv.reader(fh) if len(r) == 2]


def _rows_umudga(d: Path) -> list[tuple[str, int, str, str]]:
    out = []
    for f in sorted(d.glob("*.txt")):
        out += [(f"[dns] {x.strip().lower()}", 1, "umudga", f.stem) for x in f.read_text(encoding="utf-8").split()]
    return out


def _rows_urls(d: Path) -> list[tuple[str, int, str, str]]:
    """Phishing/legitimate URLs reduced to path+query, the part Zeek's http_uri carries (D-STRINGS-URL)."""
    out = []
    with next(d.glob("*.csv")).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                parts = urlsplit(r["url"].strip())
            except ValueError:
                continue
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            phish = r["status"] == "phishing"
            out.append((f"[uri] {path}", int(phish), "url_phish" if phish else "url_legit", r["status"]))
    return out


def _rows_ua_browser(d: Path) -> list[tuple[str, int, str, str]]:
    with gzip.open(next(d.glob("*.json.gz")), "rt", encoding="utf-8") as fh:
        return [(f"[ua] {u['userAgent']}", 0, "ua_browser", u.get("deviceCategory", "")) for u in json.load(fh)]


def _rows_ua_tool(d: Path) -> list[tuple[str, int, str, str]]:
    """Attack-tool UA patterns (kept categories only), wildcards stripped to their longest literal fragment."""
    out = [(f"[ua] {ua}", 1, "ua_tool", "default") for ua in UA_TOOL_DEFAULTS]
    with next(d.glob("*.csv")).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["metadata_category"].strip().lower() not in UA_TOOL_CATEGORIES:
                continue
            frag = max(r["http_user_agent"].replace("?", "*").split("*"), key=len).strip()
            if len(frag) >= 4 and "<" not in frag:
                out.append((f"[ua] {frag}", 1, "ua_tool", r["metadata_category"].strip()))
    return out


READERS = {
    "tranco": ("tranco", _rows_tranco), "umudga": ("umudga", _rows_umudga), "url": ("hannousse", _rows_urls),
    "ua_browser": ("intoli", _rows_ua_browser), "ua_tool": ("mthcht", _rows_ua_tool),
}


def load_sources(raw: Path, max_chars: int) -> tuple[pl.DataFrame, dict[str, int]]:
    """All candidate strings, truncated, deduplicated by value; values seen with both labels are dropped."""
    rows = [r for _, (sub, fn) in READERS.items() for r in fn(raw / sub)]
    df = pl.DataFrame(rows, schema={"text": pl.String, "label": pl.Int8, "source": pl.String, "group": pl.String},
                      orient="row").with_columns(pl.col("text").str.slice(0, max_chars))
    conflicts = df.group_by("text").agg(pl.col("label").n_unique().alias("k")).filter(pl.col("k") > 1)["text"]
    stats = {"candidates": df.height, "label_conflicts_dropped": conflicts.len()}
    df = (df.filter(~pl.col("text").is_in(conflicts.implode()))
          .unique(subset="text", keep="first", maintain_order=True))
    stats["distinct"] = df.height
    return df, stats


def build_string_set(raw: Path, cfg: StringsConfig, seed: int) -> tuple[pl.DataFrame, dict[str, int]]:
    """Sample value-disjoint train/val/test items per source; DGA test uses only held-out families."""
    df, stats = load_sources(raw, cfg.max_chars)
    rng = np.random.default_rng(seed)
    families = sorted(df.filter(pl.col("source") == "umudga")["group"].unique().to_list())
    test_fams = set(families[3::4])
    total = sum(cfg.per_source.values())
    parts = []
    for src, n_train in cfg.per_source.items():
        n_val = round(cfg.val_items * n_train / total)
        n_test = round(cfg.test_items * n_train / total)
        pool = df.filter(pl.col("source") == src).sort("text")
        if src == "umudga":
            tr_pool = pool.filter(~pl.col("group").is_in(list(test_fams)))
            te_pool = pool.filter(pl.col("group").is_in(list(test_fams)))
            tr_pool = tr_pool[rng.permutation(tr_pool.height)]
            te_pool = te_pool[rng.permutation(te_pool.height)]
            take = [("train", tr_pool[:n_train]), ("val", tr_pool[n_train: n_train + n_val]), ("test", te_pool[:n_test])]
        else:
            pool = pool[rng.permutation(pool.height)]
            take = [("train", pool[:n_train]), ("val", pool[n_train: n_train + n_val]),
                    ("test", pool[n_train + n_val: n_train + n_val + n_test])]
        for split, part in take:
            want = {"train": n_train, "val": n_val, "test": n_test}[split]
            if part.height < want:
                logger.bind(source=src, split=split, have=part.height, want=want).warning("string source short")
            parts.append(part.with_columns(split=pl.lit(split)))
    out = pl.concat(parts).with_columns(id=pl.col("text").map_elements(string_id, return_dtype=pl.String))
    stats |= {f"{s}_items": out.filter(pl.col("split") == s).height for s in ("train", "val", "test")}
    stats["dga_test_families"] = len(test_fams)
    return out.select("id", "text", "label", "source", "group", "split"), stats


def shape_features(texts: list[str]) -> np.ndarray:
    """Length/entropy/character-class control features (the 'is it trivial?' baseline for the text view)."""
    feats = []
    for t in texts:
        body = t.split("] ", 1)[-1]
        n = max(len(body), 1)
        counts = np.unique(list(body), return_counts=True)[1] if body else np.array([1])
        p = counts / counts.sum()
        feats.append([
            math.log1p(len(body)), float(-(p * np.log2(p)).sum()), sum(c.isdigit() for c in body) / n,
            sum(c.isupper() for c in body) / n, sum(not c.isalnum() for c in body) / n, body.count(".") / n,
            float(t.startswith("[dns]")), float(t.startswith("[uri]")), float(t.startswith("[ua]")),
        ])
    return np.asarray(feats, dtype=np.float32)
