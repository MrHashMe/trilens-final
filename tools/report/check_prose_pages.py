r"""Prose-only word counter and Quarto prose-only page checker for docs/final_report.md (Spec §10).

Strips ONLY non-prose elements excluded by the rubric:
- HTML comments (``<!-- ... -->``)
- Fenced code and Mermaid diagram blocks (```` ```...``` ````)
- Markdown table rows (``^|...``)
- Image embeds (``^![...](...)``)
- Explicitly labelled figure/table captions (``^\\*(?:Figure|Table|Fig\\.|Tab\\.)\\s+\\d+``)

Normal italicised prose (e.g. ``*Primary:* ...`` or ``*This matters.*``) is NEVER stripped.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_HTML_COMMENT = re.compile(r"<!--.*?-->", flags=re.S)
_FENCED_BLOCK = re.compile(r"(?m)^```[^\n]*\n.*?^```\s*$", flags=re.S)
_TABLE_ROW = re.compile(r"(?m)^\|.*$")
_IMAGE_LINE = re.compile(r"(?m)^!\[[^\]]*\]\([^)]+\)\s*$")
_STRICT_CAPTION = re.compile(r"(?m)^\*(?:Figure|Table|Fig\.|Tab\.)\s+\d+.*$")
_WORD = re.compile(r"\w+")

MIN_PROSE_WORDS = 1_800
MAX_PROSE_WORDS = 2_850
MIN_PROSE_PAGES = 5.0
MAX_PROSE_PAGES = 8.0


def extract_prose(markdown: str) -> str:
    """Return prose-only markdown with tables, figures, strict captions, code blocks and comments removed."""
    text = _HTML_COMMENT.sub("", markdown)
    text = _FENCED_BLOCK.sub("", text)
    text = _TABLE_ROW.sub("", text)
    text = _IMAGE_LINE.sub("", text)
    text = _STRICT_CAPTION.sub("", text)
    return text


def count_prose_words(markdown: str) -> int:
    """Count words in the prose-only portion of a Markdown report."""
    return len(_WORD.findall(extract_prose(markdown)))


def _pdf_page_count(pdf_path: Path) -> int | None:
    """Count PDF pages using pure-Python regex fallback (zero extra dependencies)."""
    data = pdf_path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page\b", data))
    return pages if pages > 0 else None


def check_prose_pages(report_path: Path, render_quarto: bool = False) -> dict[str, object]:
    """Check prose word budget and optionally verify prose-only page count via Quarto."""
    raw = report_path.read_text(encoding="utf-8")
    prose = extract_prose(raw)
    words = len(_WORD.findall(prose))
    result: dict[str, object] = {
        "report": report_path.as_posix(),
        "prose_words": words,
        "min_prose_words": MIN_PROSE_WORDS,
        "max_prose_words": MAX_PROSE_WORDS,
        "words_ok": MIN_PROSE_WORDS <= words <= MAX_PROSE_WORDS,
        "prose_pages": None,
        "pages_ok": None,
        "quarto_status": "not_requested",
    }
    if not render_quarto:
        return result
    quarto = shutil.which("quarto")
    if quarto is None:
        result["quarto_status"] = "quarto_not_installed"
        return result
    with tempfile.TemporaryDirectory(prefix="trilens_prose_") as tmp:
        tmp_dir = Path(tmp)
        md_file = tmp_dir / "prose_only.md"
        front_matter = (
            "---\n"
            "format:\n"
            "  typst:\n"
            "    papersize: a4\n"
            "    fontsize: 10.5pt\n"
            "    margin:\n"
            "      x: 2.2cm\n"
            "      y: 2.2cm\n"
            "---\n\n"
        )
        md_file.write_text(front_matter + prose, encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [quarto, "render", str(md_file), "--to", "typst"],
            capture_output=True,
            text=True,
            check=False,
        )
        pdf = tmp_dir / "prose_only.pdf"
        if proc.returncode != 0 or not pdf.is_file():
            result["quarto_status"] = f"render_failed: {proc.stderr.strip()[:200]}"
            return result
        pages = _pdf_page_count(pdf)
        result["prose_pages"] = pages
        result["pages_ok"] = pages is not None and (MIN_PROSE_PAGES <= pages <= MAX_PROSE_PAGES)
        result["quarto_status"] = "ok"
    return result


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint printing JSON summary of prose word count (and optional Quarto page count)."""
    ap = argparse.ArgumentParser(
        description="Verify prose-only word and page limits on docs/final_report.md."
    )
    ap.add_argument("report", nargs="?", type=Path, default=Path("docs/final_report.md"))
    ap.add_argument(
        "--quarto", action="store_true", help="also render prose-only PDF via quarto to verify pages"
    )
    args = ap.parse_args(argv)
    res = check_prose_pages(args.report, render_quarto=args.quarto)
    sys.stdout.write(json.dumps(res, indent=1) + "\n")
    if not res["words_ok"] or res["pages_ok"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
