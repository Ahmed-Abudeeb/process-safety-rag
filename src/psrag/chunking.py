"""Two chunking strategies, compared in ``results/chunking_comparison.md``.

``fixed``
    Sliding window of N words with overlap, ignoring document structure. Simple,
    robust baseline; can cut a sentence or a finding in half.

``structure``
    Paragraph-aware packing: split each page into paragraphs (blank-line
    boundaries), detect section headings (numbered "3.2 Pressure Relief", or
    short Title-Case / ALL-CAPS lines) and pack consecutive paragraphs up to a
    target size without crossing a heading. Each chunk is prefixed with its
    section title, which gives BM25 and the embedding model extra context
    ("Key Findings", "Recommendations", "Root Causes"...).

Both strategies keep the page number(s) of every chunk for citations.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable

from .parse import Page


@dataclass
class Chunk:
    """A retrievable passage with provenance."""

    chunk_id: str
    report_id: str
    page_start: int
    page_end: int
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def pages_label(self) -> str:
        return f"p. {self.page_start}" if self.page_start == self.page_end else f"pp. {self.page_start}-{self.page_end}"


_NUMBERED_HEADING = re.compile(r"^(?:\d+(?:\.\d+){0,3}|[A-Z]\.\d*|appendix [A-Z])\.?\s+[A-Z][^.!?]{2,90}$", re.I)


def is_heading(par: str) -> bool:
    """Heuristic heading detector for CSB report layouts."""
    s = par.strip()
    if not s or len(s) > 100 or s.endswith((".", ",", ";", ":")):
        return False
    words = s.split()
    if len(words) > 12:
        return False
    if _NUMBERED_HEADING.match(s):
        return True
    if s.isupper() and len(words) >= 1 and any(c.isalpha() for c in s):
        return True
    caps = sum(w[0].isupper() for w in words if w[0].isalpha())
    alpha = sum(1 for w in words if w[0].isalpha())
    return alpha >= 2 and caps / alpha >= 0.8 and not re.search(r"\d{3,}", s)


def chunk_fixed(pages: Iterable[Page], size_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    """Sliding word window over the concatenated document, tracking page spans."""
    pages = list(pages)
    if not pages:
        return []
    words: list[str] = []
    word_pages: list[int] = []
    for p in pages:
        toks = p.text.split()
        words.extend(toks)
        word_pages.extend([p.page] * len(toks))
    rid = pages[0].report_id
    step = max(1, size_words - overlap_words)
    out: list[Chunk] = []
    for n, start in enumerate(range(0, len(words), step)):
        end = min(len(words), start + size_words)
        if end - start < 20 and out:
            break
        out.append(
            Chunk(f"{rid}::f{n:04d}", rid, word_pages[start], word_pages[end - 1], "", " ".join(words[start:end]))
        )
        if end == len(words):
            break
    return out


def _split_long(text: str, max_words: int) -> list[str]:
    """Split an over-long paragraph on sentence boundaries."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"])", text)
    parts, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > max_words:
            parts.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        parts.append(" ".join(cur))
    # hard split for pathological "sentences" (tables)
    final = []
    for p in parts:
        w = p.split()
        final.extend(" ".join(w[i : i + max_words]) for i in range(0, len(w), max_words))
    return final


def chunk_structure(
    pages: Iterable[Page], target_words: int = 220, max_words: int = 320, min_words: int = 40
) -> list[Chunk]:
    """Paragraph/section-aware chunking (see module docstring)."""
    pages = list(pages)
    if not pages:
        return []
    rid = pages[0].report_id
    units: list[tuple[str, int, str]] = []  # (section, page, paragraph)
    section = ""
    for p in pages:
        for par in re.split(r"\n\s*\n", p.text):
            par = re.sub(r"\s+", " ", par).strip()
            if not par:
                continue
            if is_heading(par):
                section = par[:100]
                continue
            for piece in _split_long(par, max_words):
                units.append((section, p.page, piece))

    out: list[Chunk] = []
    buf: list[tuple[str, int, str]] = []

    def flush() -> None:
        if not buf:
            return
        sec = buf[0][0]
        body = " ".join(u[2] for u in buf)
        text = f"[{sec}] {body}" if sec else body
        out.append(Chunk(f"{rid}::s{len(out):04d}", rid, buf[0][1], buf[-1][1], sec, text))
        buf.clear()

    for unit in units:
        sec, _page, par = unit
        cur_words = sum(len(u[2].split()) for u in buf)
        new_section = bool(buf) and sec != buf[0][0]
        too_big = cur_words + len(par.split()) > max_words
        if buf and (too_big or (new_section and cur_words >= min_words) or cur_words >= target_words):
            flush()
        buf.append(unit)
    flush()

    # merge tiny trailing chunks into their predecessor
    merged: list[Chunk] = []
    for c in out:
        if merged and len(c.text.split()) < min_words and merged[-1].report_id == c.report_id:
            prev = merged[-1]
            merged[-1] = Chunk(prev.chunk_id, rid, prev.page_start, c.page_end, prev.section, prev.text + " " + c.text)
        else:
            merged.append(c)
    return merged


def chunk_pages(pages: Iterable[Page], strategy: str, params: dict) -> list[Chunk]:
    """Dispatch on strategy name (``"fixed"`` or ``"structure"``)."""
    if strategy == "fixed":
        return chunk_fixed(pages, **params)
    if strategy == "structure":
        return chunk_structure(pages, **params)
    raise ValueError(f"unknown chunking strategy: {strategy}")
