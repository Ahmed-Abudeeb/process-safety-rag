"""PDF -> clean page text.

CSB reports are born-digital PDFs (no OCR needed). The main noise sources are:

* running headers/footers ("U.S. Chemical Safety and Hazard Investigation Board",
  report title, page numbers) repeated on every page,
* hyphenation at line breaks ("over-\\npressure"),
* dot leaders in the table of contents ("Background ........ 12"),
* ligatures / odd unicode from the typesetting software.

We keep text *per page* so every chunk can carry an exact page reference for
citations - that is the property that makes the answers auditable.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz  # PyMuPDF


@dataclass
class Page:
    """One cleaned PDF page."""

    report_id: str
    page: int          # 1-based physical page number in the PDF
    text: str


_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}
_DOT_LEADER = re.compile(r"(?:\s?\.){4,}\s*\d*")
_PAGE_NUM_LINE = re.compile(r"^\s*(?:page\s*)?[ivxlc\d]{1,4}\s*(?:of\s*\d+)?\s*$", re.I)


def normalize_text(text: str) -> str:
    """Unicode-normalise, undo ligatures and soft hyphens, normalise quotes/dashes."""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", " - ")
    return text


def _repeated_lines(pages_lines: list[list[str]], min_frac: float = 0.3) -> set[str]:
    """Lines (normalised) that appear on many pages are running headers/footers."""
    if len(pages_lines) < 4:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        counts.update({_key(ln) for ln in lines if ln.strip()})
    threshold = max(3, int(min_frac * len(pages_lines)))
    return {k for k, c in counts.items() if c >= threshold and len(k) < 120}


def _key(line: str) -> str:
    # Digits stripped so "Page 12" and "Page 13" collapse to one key.
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_page_lines(lines: list[str], boilerplate: set[str]) -> str:
    """Remove boilerplate lines, fix hyphenation and join wrapped lines into paragraphs."""
    kept: list[str] = []
    for ln in lines:
        s = ln.rstrip()
        if not s.strip():
            kept.append("")  # paragraph boundary
            continue
        if _key(s) in boilerplate or _PAGE_NUM_LINE.match(s):
            continue
        s = _DOT_LEADER.sub(" ", s)
        kept.append(s.strip())
    text = "\n".join(kept)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)            # de-hyphenate across lines
    text = re.sub(r"(?<![\n.:;!?])\n(?!\n)", " ", text)     # unwrap soft line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_COMMON = set("the of and to in a is that for was on as with by at from were be this an or which it are not had has".split())


def text_quality(text: str) -> float:
    """Share of tokens that are very common English words (~0.3-0.45 for prose, ~0 for garbled font encodings)."""
    toks = re.findall(r"[A-Za-z]+", text.lower())
    return sum(t in _COMMON for t in toks) / len(toks) if toks else 0.0


_SECNUM = re.compile(r"\b[A-Z]?\d+(?:\.\d+)+\b")


def is_toc_page(text: str) -> bool:
    """Table-of-contents / list-of-figures pages: dense section numbers, few sentences."""
    head = text[:150].lower()
    if "table of contents" in head or head.strip().startswith(("contents", "list of figures", "list of tables")):
        return True
    words = max(1, len(text.split()))
    return len(_SECNUM.findall(text)) >= 12 and len(_SECNUM.findall(text)) / words > 0.04


def _ocr_page(page, dpi: int = 200) -> str:
    """OCR one page with Tesseract (via PyMuPDF). Requires the ``tesseract`` binary."""
    tp = page.get_textpage_ocr(dpi=dpi, full=True, language="eng")
    return page.get_text("text", textpage=tp, sort=True)


def parse_pdf(path: str | Path, report_id: str | None = None, ocr_fallback: bool = True) -> list[Page]:
    """Extract cleaned per-page text from a PDF.

    A few CSB PDFs embed fonts without a usable Unicode map, so text extraction
    returns gibberish. If more than 30% of a document's pages look garbled
    (see :func:`text_quality`), the whole document is OCR'd with Tesseract instead.
    """
    path = Path(path)
    rid = report_id or path.stem
    with fitz.open(path) as doc:
        raw = [normalize_text(p.get_text("text", sort=True)) for p in doc]
        garbled = [i for i, t in enumerate(raw) if len(t) > 200 and text_quality(t) < 0.12]
        if ocr_fallback and len(garbled) > 0.3 * max(1, len(raw)):
            # Font problems are document-wide (some pages mix garbled and clean text), so OCR every page.
            for i in range(len(raw)):
                try:
                    raw[i] = normalize_text(_ocr_page(doc[i]))
                except Exception:  # tesseract missing -> keep (and later drop) garbled text
                    break
    pages_lines = [r.splitlines() for r in raw]
    boiler = _repeated_lines(pages_lines)
    pages = []
    for i, lines in enumerate(pages_lines, start=1):
        text = clean_page_lines(lines, boiler)
        if len(text) >= 30 and not is_toc_page(text) and text_quality(text) >= 0.05:  # drop blank / TOC / garbled pages
            pages.append(Page(rid, i, text))
    return pages
