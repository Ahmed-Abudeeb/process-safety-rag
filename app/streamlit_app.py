"""Streamlit chat UI: answers with clickable citations and the retrieved passages.

Run::

    streamlit run app/streamlit_app.py

By default answers come from a free local model (Qwen2.5-3B via llama.cpp, see
``config.yaml``). If the provider is set to ``anthropic`` but no API key is
available, the app falls back to an *extractive* mode that only quotes passages.
"""

from __future__ import annotations

import os
import re

import streamlit as st

from psrag import DISCLAIMER
from psrag.config import load_config
from psrag.llm import ExtractiveLLM, effort_for, get_llm
from psrag.rag import Answer, RAGPipeline
from psrag.retrieval import load_retriever
from psrag.scrape import read_metadata

st.set_page_config(page_title="Process Safety RAG", page_icon="⚠️", layout="wide")


@st.cache_resource(show_spinner="Loading index and models...")
def load_pipeline(mode: str, k: int, offline: bool) -> RAGPipeline:
    cfg = load_config()
    meta = {r.report_id: r.__dict__ for r in read_metadata(cfg.path("metadata_csv"))}
    retr = load_retriever(cfg, with_reranker=(mode == "hybrid_rerank"))
    llm = ExtractiveLLM() if offline else get_llm(cfg, "generation")
    return RAGPipeline(retr, llm, meta, k=k, mode=mode, effort=effort_for(cfg, "generation"),
                       max_tokens=cfg["llm"]["max_tokens"])


def linkify(ans: Answer) -> str:
    """Turn [S3] markers into markdown links to the cited PDF page."""
    by_marker = {c.marker: c for c in ans.citations}

    def repl(m: re.Match) -> str:
        c = by_marker.get(m.group(1))
        if not c:
            return f"**[{m.group(1)}?]**"
        page = re.search(r"\d+", c.pages)
        url = f"{c.url}#page={page.group(0)}" if c.url and page else c.url
        return f"[[{m.group(1)}]]({url} \"{c.title}, {c.pages}\")"

    return re.sub(r"\[(S\d+)\]", repl, ans.text)


def render_answer(ans: Answer) -> None:
    st.markdown(linkify(ans))
    if ans.citations:
        st.markdown("**Sources cited**")
        for c in ans.citations:
            page = re.search(r"\d+", c.pages)
            url = f"{c.url}#page={page.group(0)}" if c.url and page else c.url
            st.markdown(f"- **[{c.marker}]** [{c.title}]({url}) - {c.pages}")
    if ans.invalid_markers:
        st.warning(f"The model cited sources that were not provided: {', '.join(ans.invalid_markers)}")
    if ans.uncited_sentences:
        st.caption(f"{ans.uncited_sentences} of {ans.total_sentences} sentences carry no citation - treat them with care.")
    with st.expander(f"Retrieved passages ({len(ans.hits)})"):
        for i, h in enumerate(ans.hits, start=1):
            cited = "✅ cited" if f"S{i}" in {c.marker for c in ans.citations} else ""
            st.markdown(f"**S{i}** · `{h.chunk.report_id}` · {h.chunk.pages_label} · score {h.score:.3f} {cited}")
            st.markdown(f"> {h.chunk.text[:1500]}")
    if ans.llm and ans.llm.input_tokens:
        st.caption(f"{ans.llm.model} · {ans.llm.input_tokens} in / {ans.llm.output_tokens} out tokens · {ans.latency_s:.1f}s")


def main() -> None:
    st.title("⚠️ Process Safety Incident Assistant")
    st.caption("Ask questions about U.S. Chemical Safety Board investigation reports. Every claim is cited to a report page.")
    st.warning(DISCLAIMER, icon="⚠️")

    cfg = load_config()
    provider = cfg["llm"]["provider"]
    can_generate = provider != "anthropic" or bool(os.environ.get("ANTHROPIC_API_KEY"))
    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox("Retrieval", ["hybrid_rerank", "hybrid", "dense", "bm25"], index=0,
                            help="hybrid = BM25 + embeddings fused with RRF; rerank adds a cross-encoder")
        k = st.slider("Passages given to the model", 3, 15, 8)
        offline = st.toggle("Extractive mode (quote passages, no LLM)", value=not can_generate, disabled=not can_generate)
        if provider == "local":
            st.caption(f"LLM: {cfg['llm']['local']['filename']} running locally on CPU (free, ~40 s per answer).")
        elif not can_generate:
            st.info("ANTHROPIC_API_KEY not set - running extractive mode.")
        meta = read_metadata(cfg.path("metadata_csv"))
        sectors = sorted({m.facility_type for m in meta if m.facility_type})
        pick = st.multiselect("Limit to CSB sector", sectors)
        st.markdown(f"**Corpus:** {len(meta)} CSB final reports")
        st.markdown("**Try:**\n- What caused the BP Texas City explosion?\n- Which incidents involved hydrofluoric acid alkylation units?\n- What role did management of change play in heat exchanger failures?")

    pipe = load_pipeline(mode, k, offline)
    allowed = {m.report_id for m in meta if m.facility_type in pick} if pick else None
    flt = (lambda rid: rid in allowed) if allowed else None

    st.session_state.setdefault("history", [])
    for q, ans in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            render_answer(ans)

    if q := st.chat_input("Ask about a CSB investigation..."):
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering..."):
                try:
                    ans = pipe.answer(q, report_filter=flt)
                except Exception as exc:  # surface API errors in the UI
                    st.error(f"Generation failed: {exc}")
                    return
            render_answer(ans)
        st.session_state.history.append((q, ans))


main()
