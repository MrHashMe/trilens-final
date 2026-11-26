"""Convert Stratosphere ``conn.log.labeled`` (IoT-23, CTU-13, CTU-SME-11) into clean Zeek ``conn.log`` + ``conn.labels.json``.

Stratosphere datasets append ``label`` and ``detailed-label`` columns to Zeek ``conn.log`` files —
often using spaces (e.g., three spaces ``   ``) rather than tabs for the trailing columns. Running
this adapter splits the ground-truth label columns into ``conn.labels.json`` (which TriLens's Zeek
parser ignores automatically) and emits a strict standard tab-separated ``conn.log`` ready for
``just predict DIR``.

Usage:
    uv run python tools/convert_conn_labeled.py path/to/conn.log.labeled [--out-dir DIR]
    uv run python tools/convert_conn_labeled.py path/to/capture_dir [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_LABEL_COLUMN_NAMES = frozenset(
    {
        "label",
        "detailed-label",
        "detailed_label",
        "sublabel",
        "attack_cat",
        "malware_label",
    }
)
_LABELED_FILE_RE = re.compile(r"^conn(?:[.-].+)?\.log\.labeled(?:\.gz)?$", re.IGNORECASE)


def _say(text: str) -> None:
    enc = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(enc, "replace").decode(enc) + "\n")


def _open_lines(path: Path) -> list[str]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines:
        lines[0] = lines[0].lstrip("\ufeff")
    return lines


def _expand_header_tokens(tokens: list[str]) -> list[str]:
    """Expand any whitespace-joined trailing header tokens (e.g., ``tunnel_parents   label   detailed-label``)."""
    out: list[str] = []
    for tok in tokens:
        stripped = tok.strip()
        if not stripped:
            continue
        if any(ch.isspace() for ch in stripped):
            out.extend(re.split(r"\s+", stripped))
        else:
            out.append(stripped)
    return out


def _split_data_row(line: str, sep: str, n_conn: int, n_lbl: int) -> tuple[list[str], list[str]]:
    """Split one ``conn.log.labeled`` data line into ``(conn_values, label_values)`` (tab or whitespace)."""
    cells = line.split(sep)
    if n_lbl == 0:
        if len(cells) == n_conn and cells:
            # Handle unlabeled-header files whose rows still carry multi-space trailing labels.
            m = re.match(r"^(\S+)\s{2,}(\S+)(?:\s{2,}(.+))?$", cells[-1].strip())
            if m:
                conn_vals = [*cells[:-1], m.group(1)]
                lbl_vals = [x for x in (m.group(2), m.group(3)) if x is not None]
                return conn_vals, lbl_vals
        return cells[:n_conn], cells[n_conn:]

    # Case 1: strictly tab-separated trailing label columns.
    if len(cells) >= n_conn + n_lbl:
        return cells[:n_conn], cells[n_conn : n_conn + n_lbl]

    # Case 2: Stratosphere space-separated trailing columns merged into the final tab cell(s).
    if len(cells) == n_conn:
        tail = cells[n_conn - 1].strip()
        parts = re.split(r"\s+", tail, maxsplit=n_lbl)
        if len(parts) >= 1 + n_lbl:
            return [*cells[: n_conn - 1], parts[0]], parts[1 : 1 + n_lbl]
        if len(parts) > 1:
            padded = parts[1:] + ["-"] * (n_lbl - (len(parts) - 1))
            return [*cells[: n_conn - 1], parts[0]], padded

    # Case 3: Mixed (e.g., tab before label, spaces before detailed-label).
    if len(cells) > n_conn:
        conn_vals = cells[:n_conn]
        tail = " ".join(cells[n_conn:]).strip()
        lbl_parts = re.split(r"\s+", tail, maxsplit=max(n_lbl - 1, 0)) if tail else []
        while len(lbl_parts) < n_lbl:
            lbl_parts.append("-")
        return conn_vals, lbl_parts[:n_lbl]

    raise ValueError(
        f"cannot split conn.log.labeled row: got {len(cells)} '{sep}'-separated cells, "
        f"expected >= {n_conn} conn columns (+ {n_lbl} label columns)"
    )


def _resolve_input_file(src: Path) -> Path:
    if src.is_file():
        return src
    if src.is_dir():
        candidates = sorted(
            (p for p in src.iterdir() if p.is_file() and _LABELED_FILE_RE.match(p.name)),
            key=lambda p: p.name,
        )
        if candidates:
            return candidates[0]
        raise FileNotFoundError(f"no conn.log.labeled file found in {src}")
    raise FileNotFoundError(f"input path does not exist: {src}")


def convert_conn_labeled(src: Path, out_dir: Path | None = None) -> dict[str, Any]:
    """Split a Stratosphere ``conn.log.labeled`` file into clean ``conn.log`` and ``conn.labels.json``.

    Args:
        src: Path to a ``conn.log.labeled`` (or ``.gz``) file, or a directory containing one.
        out_dir: Destination directory for ``conn.log`` and ``conn.labels.json`` (defaults to ``src``'s folder).

    Returns:
        Summary dictionary with output paths, row counts, and label distributions.
    """
    src_file = _resolve_input_file(src)
    dest_dir = out_dir or src_file.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    lines = _open_lines(src_file)
    sep = "\t"
    conn_fields: list[str] = []
    label_cols: list[str] = []
    out_lines: list[str] = []
    records: list[dict[str, str]] = []
    label_counts: Counter[str] = Counter()
    detailed_counts: Counter[str] = Counter()

    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        if raw.startswith("#separator"):
            token = raw[len("#separator") :].lstrip(" ")
            sep = (
                bytes(token, "ascii").decode("unicode_escape") if token.startswith("\\x") else (token or "\t")
            )
            out_lines.append(raw)
        elif raw.startswith("#fields"):
            expanded = _expand_header_tokens(raw.split(sep)[1:])
            if not expanded:
                raise ValueError(f"{src_file.name}:{line_no}: empty #fields header")
            lbls_rev: list[str] = []
            while expanded and expanded[-1].lower() in _LABEL_COLUMN_NAMES:
                lbls_rev.append(expanded.pop())
            label_cols = list(reversed(lbls_rev))
            conn_fields = expanded
            out_lines.append("#fields" + sep + sep.join(conn_fields))
        elif raw.startswith("#types"):
            expanded_t = _expand_header_tokens(raw.split(sep)[1:])
            keep_t = expanded_t[: len(conn_fields)] if conn_fields else expanded_t
            out_lines.append("#types" + sep + sep.join(keep_t))
        elif raw.startswith("#"):
            out_lines.append(raw)
        else:
            if not conn_fields:
                raise ValueError(f"{src_file.name}:{line_no}: data row before #fields header")
            conn_vals, lbl_vals = _split_data_row(raw, sep, len(conn_fields), len(label_cols))
            if len(conn_vals) != len(conn_fields):
                raise ValueError(
                    f"{src_file.name}:{line_no}: parsed {len(conn_vals)} conn values, expected {len(conn_fields)}"
                )
            out_lines.append(sep.join(conn_vals))

            row_map = dict(zip(conn_fields, conn_vals, strict=True))
            rec: dict[str, str] = {
                "uid": row_map.get("uid", "-"),
                "ts": row_map.get("ts", "-"),
                "orig_h": row_map.get("id.orig_h", "-"),
            }
            if label_cols:
                for col, val in zip(label_cols, lbl_vals, strict=False):
                    rec[col] = val
                primary_lbl = lbl_vals[0] if lbl_vals else "-"
                label_counts[primary_lbl] += 1
                if len(lbl_vals) >= 2:
                    detailed_counts[lbl_vals[1]] += 1
            elif lbl_vals:
                rec["label"] = lbl_vals[0]
                label_counts[lbl_vals[0]] += 1
                if len(lbl_vals) >= 2:
                    rec["detailed-label"] = lbl_vals[1]
                    detailed_counts[lbl_vals[1]] += 1
            records.append(rec)

    if not conn_fields:
        raise ValueError(f"{src_file.name}: missing #fields header")

    conn_out = dest_dir / "conn.log"
    labels_out = dest_dir / "conn.labels.json"
    conn_out.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")

    labels_payload: dict[str, Any] = {
        "source_file": src_file.name,
        "n_rows": len(records),
        "conn_columns": conn_fields,
        "label_columns": label_cols,
        "label_counts": dict(sorted(label_counts.items())),
        "detailed_label_counts": dict(sorted(detailed_counts.items())),
        "records": records,
    }
    labels_out.write_text(json.dumps(labels_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    return {
        "source_file": str(src_file),
        "conn_log": str(conn_out),
        "labels_json": str(labels_out),
        "n_rows": len(records),
        "label_columns": label_cols,
        "label_counts": dict(sorted(label_counts.items())),
        "detailed_label_counts": dict(sorted(detailed_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``tools/convert_conn_labeled.py``."""
    parser = argparse.ArgumentParser(
        description="Split Stratosphere conn.log.labeled into clean Zeek conn.log + conn.labels.json."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to conn.log.labeled (or .gz) file, or directory containing conn.log.labeled.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for conn.log and conn.labels.json (default: same folder as input).",
    )
    args = parser.parse_args(argv)
    summary = convert_conn_labeled(args.input_path, out_dir=args.out_dir)
    _say(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
