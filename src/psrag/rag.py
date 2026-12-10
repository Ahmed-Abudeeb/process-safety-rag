"""Answer generation with mandatory, checkable citations.

Design choices
--------------
* Sources are given to the model as numbered XML blocks ``<source id="S3" ...>``
  carrying report title, date and page span. The model must put ``[S3]``
  after every claim. This marker format is provider-neutral (works with any
  LLM behind :class:`psrag.llm.LLM`), and the markers are mapped back to
  report + page in code - the model never "types" a URL or page number itself.
* Citations are *validated*: markers that don't correspond to a supplied source
  are reported as invalid; uncited sentences are counted.
* The model is told to say it cannot answer from the sources rather than
  fall back on background knowledge - that is what turns retrieval into a
  hallucination guard (measured against a closed-book baseline in ``eval/``).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLM, LLMResponse
from .retrieval import Hit, HybridRetriever

SYSTEM_PROMPT = """You are a process safety research assistant. You answer questions about chemical \
process safety incidents using ONLY the numbered source passages provided, which are excerpts from \
U.S. Chemical Safety Board (CSB) investigation reports.

Rules:
1. Every factual sentence must end with one or more citations to the passages that support it, \
written exactly as [S1] or [S2][S5]. Cite only passage ids that appear in <sources>.
2. Use only information stated in the passages. Do not add facts from memory, even if you believe \
them to be true. Numbers, dates, chemicals, equipment and causes must match the passages exactly.
3. If the passages do not contain enough information to answer, say so plainly (for example: \
"The retrieved report excerpts do not state ...") and answer only the part that is supported.
4. When passages come from different incidents, keep the incidents distinct and name the facility.
5. Be concise and technical: lead with the direct answer, then the supporting detail. \
Do not give operational advice for a specific facility; this is a research tool."""

CLOSED_BOOK_SYSTEM = """You are a process safety expert. Answer the question about a U.S. Chemical \
Safety Board (CSB) investigation from your own knowledge. Be concise and specific (names, numbers, \
equipment, causes). If you are not sure, say so."""


@dataclass
class Citation:
    """A resolved citation marker."""

    marker: str          # "S3"
    report_id: str
    title: str
    pages: str
    url: str
    chunk_id: str


@dataclass
class Answer:
    """Final answer with resolved citations and diagnostics."""

    question: str
    text: str
    hits: list[Hit]
    citations: list[Citation]
    invalid_markers: list[str]
    uncited_sentences: int
    total_sentences: int
    llm: LLMResponse | None = None
    latency_s: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def cited_reports(self) -> list[str]:
        return sorted({c.report_id for c in self.citations})


def format_sources(hits: list[Hit], meta: dict[str, dict]) -> str:
    """Render hits as ``<source>`` blocks with provenance attributes."""
    blocks = []
    for i, h in enumerate(hits, start=1):
        m = meta.get(h.chunk.report_id, {})
        title = m.get("title", h.chunk.report_id).replace('"', "'")
        date = m.get("incident_date", "")
        blocks.append(
            f'<source id="S{i}" report="{title}" incident_date="{date}" pages="{h.chunk.pages_label}">\n'
            f"{h.chunk.text}\n</source>"
        )
    return "<sources>\n" + "\n".join(blocks) + "\n</sources>"


def build_user_prompt(question: str, hits: list[Hit], meta: dict[str, dict]) -> str:
    return f"{format_sources(hits, meta)}\n\n<question>\n{question}\n</question>"


_MARKER = re.compile(r"\[(S\d+)\]")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(*\-•])|\n+", text)
    return [p.strip() for p in parts if len(p.strip().split()) >= 4]


def resolve_citations(text: str, hits: list[Hit], meta: dict[str, dict]) -> tuple[list[Citation], list[str], int, int]:
    """Map ``[S#]`` markers to reports/pages; return (citations, invalid, uncited, total sentences)."""
    seen: dict[str, Citation] = {}
    invalid: list[str] = []
    for marker in _MARKER.findall(text):
        idx = int(marker[1:]) - 1
        if 0 <= idx < len(hits):
            if marker not in seen:
                h = hits[idx]
                m = meta.get(h.chunk.report_id, {})
                seen[marker] = Citation(
                    marker, h.chunk.report_id, m.get("title", h.chunk.report_id), h.chunk.pages_label,
                    m.get("pdf_url") or m.get("url", ""), h.chunk.chunk_id,
                )
        elif marker not in invalid:
            invalid.append(marker)
    sents = split_sentences(text)
    abstain = re.compile(r"do(es)? not (state|contain|mention|provide|specify)|not (stated|described|available)", re.I)
    uncited = sum(1 for s in sents if not _MARKER.search(s) and not abstain.search(s) and not s.endswith(":"))
    return sorted(seen.values(), key=lambda c: int(c.marker[1:])), invalid, uncited, len(sents)


class RAGPipeline:
    """retrieve -> prompt -> generate -> resolve citations."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        meta: dict[str, dict],
        k: int = 8,
        mode: str = "hybrid_rerank",
        effort: str | None = None,
        max_tokens: int = 4000,
    ) -> None:
        self.retriever, self.llm, self.meta = retriever, llm, meta
        self.k, self.mode, self.effort, self.max_tokens = k, mode, effort, max_tokens

    def retrieve(self, question: str, report_filter: Callable[[str], bool] | None = None) -> list[Hit]:
        return self.retriever.search(question, k=self.k, mode=self.mode, report_filter=report_filter)

    def answer(self, question: str, report_filter: Callable[[str], bool] | None = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, report_filter)
        if not hits:
            return Answer(question, "No relevant passages were found in the corpus.", [], [], [], 0, 0)
        resp = self.llm.complete(
            SYSTEM_PROMPT, build_user_prompt(question, hits, self.meta), max_tokens=self.max_tokens, effort=self.effort
        )
        cits, invalid, uncited, total = resolve_citations(resp.text, hits, self.meta)
        return Answer(question, resp.text, hits, cits, invalid, uncited, total, resp, time.perf_counter() - t0)


def closed_book_answer(llm: LLM, question: str, effort: str | None = None, max_tokens: int = 2000) -> LLMResponse:
    """No-retrieval baseline used in the evaluation."""
    return llm.complete(CLOSED_BOOK_SYSTEM, question, max_tokens=max_tokens, effort=effort)
