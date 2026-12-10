"""Run the evaluation suite and write tables to ``results/``.

Stages::

    python scripts/run_eval.py retrieval      # no API key needed: strategies x retrieval modes
    python scripts/run_eval.py generation     # RAG vs closed-book, LLM-as-judge (needs ANTHROPIC_API_KEY)
    python scripts/run_eval.py report         # rebuild results/README tables from saved JSONL
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

from psrag.config import load_config
from psrag.evaluation import judge_closed_book, judge_rag, load_questions, retrieval_metrics
from psrag.llm import effort_for, get_llm
from psrag.rag import RAGPipeline, closed_book_answer
from psrag.retrieval import load_retriever
from psrag.scrape import read_metadata

# Anthropic list prices, USD per million tokens (Claude Opus 5.5) - used only for the cost table.
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def run_retrieval(cfg) -> pd.DataFrame:
    qs = [q for q in load_questions(cfg.path("eval_questions")) if q.type != "unanswerable"]
    ks = cfg["eval"]["ks"]
    rows = []
    for strat in ("fixed", "structure"):
        retr = load_retriever(cfg, tag=strat, with_reranker=True)
        for mode in retr.MODES:
            per_q = []
            for q in tqdm(qs, desc=f"{strat}/{mode}"):
                hits = retr.search(q.question, k=max(ks), mode=mode)
                m = retrieval_metrics(q, hits, ks)
                per_q.append(m)
            agg = pd.DataFrame(per_q).mean().round(3).to_dict()
            rows.append({"chunking": strat, "retrieval": mode, "n_questions": len(qs), **agg})
    df = pd.DataFrame(rows)
    out = cfg.path("results_dir")
    df.to_csv(out / "retrieval_metrics.csv", index=False)
    cols = ["chunking", "retrieval", "report_recall@5", "evidence_recall@1", "evidence_recall@5", "evidence_recall@8", "evidence_mrr"]
    (out / "retrieval_metrics.md").write_text(df[cols].to_markdown(index=False))
    print(df[cols].to_markdown(index=False))
    return df


def run_generation(cfg, limit: int | None) -> None:
    qs = load_questions(cfg.path("eval_questions"))[:limit]
    meta = {r.report_id: r.__dict__ for r in read_metadata(cfg.path("metadata_csv"))}
    retr = load_retriever(cfg)
    gen = get_llm(cfg, "generation")
    judge = get_llm(cfg, "judge")
    r = cfg["retrieval"]
    rag = RAGPipeline(retr, gen, meta, k=r["final_k"], effort=effort_for(cfg, "generation"), max_tokens=cfg["llm"]["max_tokens"])
    out_path = cfg.path("results_dir") / "generation_runs.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
    with open(out_path, "a", encoding="utf-8") as fh:
        for q in tqdm([q for q in qs if q.id not in done], desc="generation"):
            try:
                ans = rag.answer(q.question)
                cited = {c.marker: ans.hits[int(c.marker[1:]) - 1].chunk.text for c in ans.citations}
                jr, ju = judge_rag(judge, q, ans.text, cited, effort_for(cfg, "judge"))
                cb = closed_book_answer(gen, q.question, effort=effort_for(cfg, "generation"))
                jc, jcu = judge_closed_book(judge, q, cb.text, effort_for(cfg, "judge"))
            except Exception as exc:
                logging.warning("question %s failed: %s", q.id, exc)
                continue
            rec = {
                "id": q.id, "type": q.type, "question": q.question, "reference": q.reference_answer,
                "gold_reports": q.report_ids,
                "rag_answer": ans.text, "rag_cited_reports": ans.cited_reports,
                "rag_citations": [c.__dict__ for c in ans.citations],
                "rag_invalid_markers": ans.invalid_markers, "rag_uncited_sentences": ans.uncited_sentences,
                "rag_total_sentences": ans.total_sentences, "rag_judgement": jr.model_dump(),
                "rag_usage": {"input_tokens": ans.llm.input_tokens, "output_tokens": ans.llm.output_tokens, "model": ans.llm.model},
                "rag_latency_s": round(ans.latency_s, 2),
                "closed_book_answer": cb.text, "closed_book_judgement": jc.model_dump(),
                "closed_book_usage": {"input_tokens": cb.input_tokens, "output_tokens": cb.output_tokens, "model": cb.model},
                "judge_usage": {"input_tokens": ju["input_tokens"] + jcu["input_tokens"],
                                "output_tokens": ju["output_tokens"] + jcu["output_tokens"]},
                "retrieved": [{"chunk_id": h.chunk.chunk_id, "report_id": h.chunk.report_id, "pages": h.chunk.pages_label} for h in ans.hits],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def _cost(usage: dict, model: str) -> float:
    pin, pout = PRICE.get(model, PRICE["claude-opus-5-5"])
    return usage["input_tokens"] / 1e6 * pin + usage["output_tokens"] / 1e6 * pout


def build_report(cfg) -> None:
    out = cfg.path("results_dir")
    recs = [json.loads(l) for l in (out / "generation_runs.jsonl").read_text().splitlines() if l.strip()]
    gen_model, judge_model = cfg["llm"]["generation_model"], cfg["llm"]["judge_model"]
    rows = []
    for r in recs:
        jr, jc = r["rag_judgement"], r["closed_book_judgement"]
        rows.append({
            "id": r["id"], "type": r["type"],
            "rag_correct": jr["correctness"],
            "rag_faithfulness": (jr["n_supported_claims"] / jr["n_claims"]) if jr["n_claims"] else 1.0,
            "rag_unsupported": len(jr["unsupported_claims"]),
            "rag_abstained": jr["abstained"],
            "rag_cites_gold_report": bool(set(r["rag_cited_reports"]) & set(r["gold_reports"])) if r["gold_reports"] else None,
            "rag_invalid_markers": len(r["rag_invalid_markers"]),
            "cb_correct": jc["correctness"], "cb_abstained": jc["abstained"],
            "cb_hallucinations": len(jc["hallucinated_specifics"]),
            "cost_rag": _cost(r["rag_usage"], gen_model), "cost_cb": _cost(r["closed_book_usage"], gen_model),
            "cost_judge": _cost(r["judge_usage"], judge_model), "latency": r["rag_latency_s"],
            "rag_input_tokens": r["rag_usage"]["input_tokens"], "rag_output_tokens": r["rag_usage"]["output_tokens"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "generation_per_question.csv", index=False)
    ans = df[df.type != "unanswerable"]
    una = df[df.type == "unanswerable"]
    summary = {
        "n_questions": len(df),
        "rag_correctness": round(ans.rag_correct.mean(), 3),
        "closed_book_correctness": round(ans.cb_correct.mean(), 3),
        "rag_faithfulness": round(df.rag_faithfulness.mean(), 3),
        "rag_answers_fully_faithful": round((df.rag_unsupported == 0).mean(), 3),
        "rag_cites_gold_report": round(ans.rag_cites_gold_report.astype(float).mean(), 3),
        "rag_invalid_citation_markers": int(df.rag_invalid_markers.sum()),
        "closed_book_answers_with_hallucination": round((ans.cb_hallucinations > 0).mean(), 3),
        "rag_answers_with_unsupported_claim": round((ans.rag_unsupported > 0).mean(), 3),
        "closed_book_hallucinated_specifics_total": int(ans.cb_hallucinations.sum()),
        "rag_unsupported_claims_total": int(ans.rag_unsupported.sum()),
        "unanswerable_rag_abstention_rate": round(una.rag_abstained.mean(), 3) if len(una) else None,
        "unanswerable_closed_book_abstention_rate": round(una.cb_abstained.mean(), 3) if len(una) else None,
        "mean_cost_per_rag_answer_usd": round(df.cost_rag.mean(), 4),
        "mean_rag_input_tokens": int(df.rag_input_tokens.mean()),
        "mean_rag_output_tokens": int(df.rag_output_tokens.mean()),
        "eval_total_cost_usd": round(df[["cost_rag", "cost_cb", "cost_judge"]].sum().sum(), 2),
        "median_latency_s": round(df.latency.median(), 1),
    }
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    by_type = ans.groupby("type")[["rag_correct", "cb_correct", "rag_faithfulness"]].mean().round(2)
    (out / "generation_by_type.md").write_text(by_type.to_markdown())
    print(json.dumps(summary, indent=2))
    print(by_type.to_markdown())

    # sample for manual review
    rng = random.Random(7)
    sample = rng.sample(recs, min(cfg["eval"]["manual_sample_size"], len(recs)))
    with open(out / "manual_review_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps({k: r[k] for k in ("id", "question", "reference", "rag_answer", "rag_citations", "rag_judgement")}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["retrieval", "generation", "report"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    cfg.path("results_dir").mkdir(exist_ok=True)
    if args.stage == "retrieval":
        run_retrieval(cfg)
    elif args.stage == "generation":
        run_generation(cfg, args.limit)
        build_report(cfg)
    else:
        build_report(cfg)


if __name__ == "__main__":
    main()
