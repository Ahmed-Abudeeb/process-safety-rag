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
    revision_note: str = ""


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


# ------------------------------------------------------- NLI faithfulness (free, local)

_CITE = re.compile(r"\[(S\d+)\]")
_ABSTAIN = re.compile(
    r"do(es)? not (state|contain|mention|provide|specify|include)|not (stated|described|available|provided|specified)"
    r"|cannot (be )?(determine|answer)|no information",
    re.I,
)


def clean_claim(sentence: str) -> str:
    """Remove citation markers and the whitespace they leave (NLI models are sensitive to "failed ." vs "failed.")."""
    s = _CITE.sub("", sentence)
    s = re.sub(r"\s+([.,;:!?)])", r"\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()


class NLIFaithfulness:
    """Sentence-level citation faithfulness with an NLI cross-encoder.

    For each sentence of an answer, strip its ``[S#]`` markers and check whether
    *at least one* of the passages it cites entails it (premise = passage,
    hypothesis = sentence). Sentences without a citation count as unsupported,
    unless they are abstentions ("the excerpts do not state ..."). This is the
    same idea as the claim-level faithfulness metrics in RAGAS / ARES, but uses
    a small open NLI model instead of an LLM judge.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")
        id2label = self.model.model.config.id2label
        self.entail_idx = next(i for i, l in id2label.items() if l.lower().startswith("entail"))

    @staticmethod
    def _windows(passage: str, size: int = 3) -> list[str]:
        """Overlapping windows of ``size`` sentences (SummaC-style): keeps premises short enough for the NLI model."""
        sents = [x for x in re.split(r"(?<=[.!?])\s+", passage) if x.strip()]
        if len(sents) <= size:
            return [passage]
        return [" ".join(sents[i : i + size]) for i in range(0, len(sents) - size + 1)]

    def sentence_supported(self, sentence: str, passages: list[str]) -> tuple[bool, float]:
        """True if any window of any cited passage entails the claim (entailment is the top label)."""
        hyp = clean_claim(sentence)
        premises = [w for p in passages for w in self._windows(p)]
        if not premises:
            return False, 0.0
        import numpy as np

        logits = np.asarray(self.model.predict([(w, hyp) for w in premises], batch_size=32)).reshape(len(premises), -1)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        best = int(probs[:, self.entail_idx].argmax())
        return bool(probs[best].argmax() == self.entail_idx), float(probs[best, self.entail_idx])

    def score_answer(self, answer: str, cited_passages: dict[str, str]) -> dict:
        """Per-sentence verdicts, scored two ways.

        * **strict** - a sentence is checked only against the passages cited *in that sentence*.
        * **lenient** - an uncited sentence inherits the citations of the next cited sentence in
          the same paragraph (small models often cite once at the end of a paragraph).
        Abstention sentences ("the excerpts do not state ...") are not counted as claims.
        """
        from .rag import split_sentences

        rows = []
        for para in re.split(r"\n\s*\n|\n(?=[-*•\d])", answer):
            sents = [x for x in split_sentences(para) if not (_ABSTAIN.search(x) and not _CITE.search(x))]
            inherited: list[str] = []
            for sent in reversed(sents):  # walk backwards so earlier sentences inherit later markers
                own = _CITE.findall(sent)
                if own:
                    inherited = own
                markers = own or inherited
                passages = [cited_passages[m] for m in markers if m in cited_passages]
                ok, p = self.sentence_supported(sent, passages) if passages else (False, 0.0)
                rows.append({"sentence": sent, "markers": own, "inherited": not own and bool(markers),
                             "supported": ok, "p_entail": round(p, 3)})
        rows.reverse()
        n = len(rows)
        strict = sum(r["supported"] and not r["inherited"] for r in rows)
        lenient = sum(r["supported"] for r in rows)
        return {
            "n_claims": n,
            "n_supported_strict": strict,
            "n_supported": lenient,
            "faithfulness_strict": (strict / n) if n else None,
            "faithfulness": (lenient / n) if n else None,
            "sentences": rows,
        }
