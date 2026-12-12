"""Run the evaluation suite and write tables to ``results/``.

Stages::

    python scripts/run_eval.py retrieval      # no API key needed: strategies x retrieval modes
    python scripts/run_eval.py generation     # RAG + closed-book answers with the configured LLM (local by default)
    python scripts/run_eval.py faithfulness   # NLI check: is each cited sentence entailed by its passages?
    python scripts/run_eval.py report         # merge with results/correctness_grades.jsonl -> summary tables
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
    use_llm_judge = cfg["eval"].get("judge", "manual") == "llm"
    judge = get_llm(cfg, "judge") if use_llm_judge else None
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
                cb = closed_book_answer(gen, q.question, effort=effort_for(cfg, "generation"), max_tokens=500)
                if use_llm_judge:
                    jr, ju = judge_rag(judge, q, ans.text, cited, effort_for(cfg, "judge"))
                    jc, jcu = judge_closed_book(judge, q, cb.text, effort_for(cfg, "judge"))
                    jr, jc = jr.model_dump(), jc.model_dump()
                else:  # graded separately: NLI faithfulness + manual correctness grades
                    jr = jc = None
                    ju = jcu = {"input_tokens": 0, "output_tokens": 0}
            except Exception as exc:
                logging.warning("question %s failed: %s", q.id, exc)
                continue
            rec = {
                "id": q.id, "type": q.type, "question": q.question, "reference": q.reference_answer,
                "gold_reports": q.report_ids,
                "rag_answer": ans.text, "rag_cited_reports": ans.cited_reports,
                "rag_citations": [c.__dict__ for c in ans.citations],
                "rag_invalid_markers": ans.invalid_markers, "rag_uncited_sentences": ans.uncited_sentences,
                "rag_total_sentences": ans.total_sentences, "rag_judgement": jr,
                "rag_cited_passages": cited,
                "rag_usage": {"input_tokens": ans.llm.input_tokens, "output_tokens": ans.llm.output_tokens, "model": ans.llm.model},
                "rag_latency_s": round(ans.latency_s, 2),
                "closed_book_answer": cb.text, "closed_book_judgement": jc,
                "closed_book_usage": {"input_tokens": cb.input_tokens, "output_tokens": cb.output_tokens, "model": cb.model},
                "judge_usage": {"input_tokens": ju["input_tokens"] + jcu["input_tokens"],
                                "output_tokens": ju["output_tokens"] + jcu["output_tokens"]},
                "retrieved": [{"chunk_id": h.chunk.chunk_id, "report_id": h.chunk.report_id, "pages": h.chunk.pages_label} for h in ans.hits],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            logging.info("%s done in %.0fs", q.id, ans.latency_s)


def run_faithfulness(cfg) -> None:
    """NLI faithfulness for every RAG answer -> results/faithfulness.jsonl."""
    from psrag.evaluation import NLIFaithfulness

    out = cfg.path("results_dir")
    recs = [json.loads(l) for l in (out / "generation_runs.jsonl").read_text().splitlines() if l.strip()]
    nli = NLIFaithfulness(cfg["eval"]["nli_model"])
    with open(out / "faithfulness.jsonl", "w", encoding="utf-8") as fh:
        for r in tqdm(recs, desc="nli"):
            res = nli.score_answer(r["rag_answer"], r["rag_cited_passages"])
            fh.write(json.dumps({"id": r["id"], **res}, ensure_ascii=False) + "\n")


def _load(path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {d["id"]: d for d in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


def build_report(cfg) -> None:
    """Merge generation runs, NLI faithfulness and correctness grades into summary tables."""
    out = cfg.path("results_dir")
    recs = [json.loads(l) for l in (out / "generation_runs.jsonl").read_text().splitlines() if l.strip()]
    faith = _load(out / "faithfulness.jsonl")
    grades = _load(cfg.path("results_dir") / "correctness_grades.jsonl")
    current = {q.id: q for q in load_questions(cfg.path("eval_questions"))}
    rows = []
    for r in recs:
        if r["id"] in current:  # test-set corrections made after generation (see revision_note)
            r["type"], r["gold_reports"] = current[r["id"]].type, current[r["id"]].report_ids
        g, f = grades.get(r["id"], {}), faith.get(r["id"], {})
        rows.append({
            "id": r["id"], "type": r["type"],
            "rag_correct": g.get("rag_correct"), "cb_correct": g.get("cb_correct"),
            "rag_abstained": g.get("rag_abstained"), "cb_abstained": g.get("cb_abstained"),
            "cb_hallucinations": len(g.get("cb_hallucinated_specifics", [])) if g else None,
            "rag_wrong_specifics": len(g.get("rag_wrong_specifics", [])) if g else None,
            "rag_faithfulness": f.get("faithfulness"), "rag_faithfulness_strict": f.get("faithfulness_strict"),
            "rag_claims": f.get("n_claims"),
            "rag_cites_gold_report": bool(set(r["rag_cited_reports"]) & set(r["gold_reports"])) if r["gold_reports"] else None,
            "rag_has_citation": bool(r["rag_citations"]),
            "rag_invalid_markers": len(r["rag_invalid_markers"]),
            "latency_s": r["rag_latency_s"],
            "rag_input_tokens": r["rag_usage"]["input_tokens"], "rag_output_tokens": r["rag_usage"]["output_tokens"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "generation_per_question.csv", index=False)
    ans, una = df[df.type != "unanswerable"], df[df.type == "unanswerable"]
    graded = ans.dropna(subset=["rag_correct"])

    def mean(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return round(float(s.mean()), 3) if len(s) else None

    summary = {
        "generator": recs[0]["rag_usage"]["model"] if recs else None,
        "n_questions": len(df), "n_answerable": len(ans), "n_unanswerable": len(una), "n_graded": len(graded),
        "rag_correctness": mean(graded.rag_correct),
        "closed_book_correctness": mean(graded.cb_correct),
        "rag_fully_correct_share": mean(graded.rag_correct == 1),
        "closed_book_fully_correct_share": mean(graded.cb_correct == 1),
        "rag_nli_faithfulness": mean(df.rag_faithfulness),
        "rag_nli_faithfulness_strict": mean(df.rag_faithfulness_strict),
        "rag_answers_fully_faithful": mean(df.rag_faithfulness.dropna() == 1),
        "rag_answers_with_citation": mean(ans.rag_has_citation),
        "rag_cites_gold_report": mean(ans.rag_cites_gold_report.astype(float)),
        "rag_invalid_citation_markers": int(df.rag_invalid_markers.sum()),
        "closed_book_answers_with_hallucination": mean(graded.cb_hallucinations > 0),
        "closed_book_hallucinated_specifics_total": int(graded.cb_hallucinations.sum()) if len(graded) else None,
        "rag_answers_with_wrong_specific": mean(graded.rag_wrong_specifics > 0),
        "rag_wrong_specifics_total": int(graded.rag_wrong_specifics.sum()) if len(graded) else None,
        "unanswerable_rag_abstention_rate": mean(una.rag_abstained),
        "unanswerable_closed_book_abstention_rate": mean(una.cb_abstained),
        "median_rag_latency_s": round(float(df.latency_s.median()), 1),
        "mean_rag_input_tokens": int(df.rag_input_tokens.mean()),
        "mean_rag_output_tokens": int(df.rag_output_tokens.mean()),
        "api_cost_usd": 0.0,
    }
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    by_type = graded.groupby("type")[["rag_correct", "cb_correct", "rag_faithfulness"]].mean().round(2)
    by_type["n"] = graded.groupby("type").size()
    (out / "generation_by_type.md").write_text(by_type.to_markdown())
    print(json.dumps(summary, indent=2))
    print(by_type.to_markdown())

    rng = random.Random(7)
    sample = rng.sample(recs, min(cfg["eval"]["manual_sample_size"], len(recs)))
    with open(out / "manual_review_sample.jsonl", "w", encoding="utf-8") as fh:
        for r in sample:
            fh.write(json.dumps({"id": r["id"], "question": r["question"], "rag_answer": r["rag_answer"],
                                 "faithfulness": faith.get(r["id"], {})}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["retrieval", "generation", "faithfulness", "report"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    cfg.path("results_dir").mkdir(exist_ok=True)
    if args.stage == "retrieval":
        run_retrieval(cfg)
    elif args.stage == "generation":
        run_generation(cfg, args.limit)
    elif args.stage == "faithfulness":
        run_faithfulness(cfg)
    else:
        build_report(cfg)


if __name__ == "__main__":
    main()
