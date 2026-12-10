"""Evaluation: retrieval recall@k, answer correctness, citation faithfulness, closed-book baseline.

Test set format (``eval/questions.jsonl``), one JSON object per line::

    {"id": "q01", "question": "...", "reference_answer": "...",
     "report_ids": ["bp-america-texas-city-refinery-explosion"],
     "evidence": ["exact short quote from the report", ...],
     "type": "factual" | "causal" | "recommendation" | "cross_report" | "unanswerable"}

Retrieval metrics (no LLM needed)
    * report recall@k  - a gold report appears among the top-k chunks
    * evidence recall@k - a gold evidence quote is (fuzzily) contained in a top-k chunk;
      stricter: the right *passage* was found, not just the right document
    * MRR on evidence

Generation metrics (LLM-as-judge, with a manually reviewed sample)
    * correctness (0 / 0.5 / 1) vs. the reference answer
    * faithfulness: share of the answer's claims supported by the passages it cites
    * citation validity: markers that point to non-existent sources
    * closed-book baseline: same questions without retrieval; we count
      *hallucinations* = specific claims that contradict or go beyond the reference
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .llm import LLM
from .retrieval import Hit


@dataclass
class EvalQuestion:
    id: str
    question: str
    reference_answer: str
    report_ids: list[str]
    evidence: list[str]
    type: str = "factual"


def load_questions(path: Path) -> list[EvalQuestion]:
    with open(path, encoding="utf-8") as fh:
        return [EvalQuestion(**json.loads(line)) for line in fh if line.strip()]


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9%.' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def evidence_in(text: str, quote: str, min_overlap: float = 0.8) -> bool:
    """True if ``quote`` appears in ``text`` (exact after normalisation, or >=80% of its word 4-grams)."""
    t, q = _norm(text), _norm(quote)
    if q in t:
        return True
    qw = q.split()
    if len(qw) < 6:
        return False
    grams = {" ".join(qw[i : i + 4]) for i in range(len(qw) - 3)}
    found = sum(1 for g in grams if g in t)
    return found / len(grams) >= min_overlap


def retrieval_metrics(q: EvalQuestion, hits: list[Hit], ks: list[int]) -> dict:
    """Per-question retrieval metrics at several cut-offs."""
    out: dict[str, float] = {}
    gold = set(q.report_ids)
    ev_rank = 0
    for rank, h in enumerate(hits, start=1):
        if any(evidence_in(h.chunk.text, e) for e in q.evidence):
            ev_rank = rank
            break
    for k in ks:
        top = hits[:k]
        out[f"report_recall@{k}"] = float(bool(gold & {h.chunk.report_id for h in top}))
        out[f"evidence_recall@{k}"] = float(0 < ev_rank <= k)
    out["evidence_mrr"] = 1.0 / ev_rank if ev_rank else 0.0
    return out


# ----------------------------------------------------------------- LLM judge


class RAGJudgement(BaseModel):
    correctness: Literal[0, 0.5, 1] = Field(
        description="1 = consistent with the reference and answers the question; 0.5 = partially; 0 = wrong or missing"
    )
    n_claims: int = Field(description="Number of distinct factual claims in the answer")
    n_supported_claims: int = Field(description="Claims fully supported by the passages they cite")
    unsupported_claims: list[str] = Field(description="Claims not supported by their cited passages (verbatim-ish)")
    abstained: bool = Field(description="True if the answer says the sources do not contain the answer")
    rationale: str


class ClosedBookJudgement(BaseModel):
    correctness: Literal[0, 0.5, 1]
    abstained: bool = Field(description="True if the answer declines or says it is unsure without giving specifics")
    hallucinated_specifics: list[str] = Field(
        description="Specific facts (numbers, chemicals, equipment, causes, dates, names) that contradict the reference "
        "answer or are presented as fact but are not supported by it"
    )
    rationale: str


JUDGE_SYSTEM = """You are a strict evaluator of a question-answering system over U.S. Chemical Safety Board \
reports. Grade against the reference answer written by a human from the report. Paraphrases are fine; \
different numbers, chemicals, equipment, causes or incidents are not. Extra correct detail is not penalised \
for correctness, but every claim must be checked against the passages it cites."""


def judge_rag(llm: LLM, q: EvalQuestion, answer_text: str, cited_passages: dict[str, str], effort: str | None) -> tuple[RAGJudgement, dict]:
    passages = "\n".join(f'<passage id="{k}">\n{v}\n</passage>' for k, v in cited_passages.items()) or "(none cited)"
    user = (
        f"<question>{q.question}</question>\n<reference_answer>{q.reference_answer}</reference_answer>\n"
        f"<answer>\n{answer_text}\n</answer>\n<cited_passages>\n{passages}\n</cited_passages>\n\n"
        "Grade correctness against the reference, then check each claim in the answer against the passage(s) "
        "cited right after it. A claim with no citation counts as unsupported."
    )
    j, resp = llm.complete_json(JUDGE_SYSTEM, user, RAGJudgement, max_tokens=3000, effort=effort)
    return j, {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}


def judge_closed_book(llm: LLM, q: EvalQuestion, answer_text: str, effort: str | None) -> tuple[ClosedBookJudgement, dict]:
    user = (
        f"<question>{q.question}</question>\n<reference_answer>{q.reference_answer}</reference_answer>\n"
        f"<answer>\n{answer_text}\n</answer>\n\nGrade the answer and list hallucinated specifics."
    )
    j, resp = llm.complete_json(JUDGE_SYSTEM, user, ClosedBookJudgement, max_tokens=3000, effort=effort)
    return j, {"input_tokens": resp.input_tokens, "output_tokens": resp.output_tokens}
