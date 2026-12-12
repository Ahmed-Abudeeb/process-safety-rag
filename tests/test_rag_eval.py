from psrag.evaluation import EvalQuestion, evidence_in, retrieval_metrics
from psrag.llm import ExtractiveLLM, LLMResponse
from psrag.rag import RAGPipeline, build_user_prompt, resolve_citations

META = {"plant-b": {"title": "Plant B HF Release", "pdf_url": "https://example.org/b.pdf", "incident_date": "2019-06-21"}}


class FakeLLM:
    name = "fake"

    def __init__(self, text):
        self.text = text
        self.last_user = None

    def complete(self, system, user, *, max_tokens=4000, effort=None):
        self.last_user = user
        return LLMResponse(self.text, "fake-model", 100, 20)


def test_prompt_contains_provenance(retriever):
    hits = retriever.search("HF alkylation", k=2, mode="hybrid")
    p = build_user_prompt("What was released?", hits, META)
    assert '<source id="S1"' in p and 'report="Plant B HF Release"' in p and "pages=" in p
    assert "<question>" in p


def test_resolve_citations_valid_invalid_uncited(retriever):
    hits = retriever.search("HF alkylation", k=2, mode="hybrid")
    text = "HF was released from the alkylation unit [S1]. A pipe elbow ruptured [S9]. The company was fined heavily."
    cits, invalid, uncited, total = resolve_citations(text, hits, META)
    assert [c.marker for c in cits] == ["S1"]
    assert cits[0].url.startswith("https://example.org/b.pdf")
    assert invalid == ["S9"]
    assert uncited == 1 and total == 3


def test_pipeline_end_to_end_with_fake_llm(retriever):
    llm = FakeLLM("A corroded elbow ruptured and released HF [S1].")
    pipe = RAGPipeline(retriever, llm, META, k=3, mode="hybrid")
    ans = pipe.answer("What failed in the HF alkylation unit?")
    assert ans.cited_reports == ["plant-b"]
    assert ans.uncited_sentences == 0 and not ans.invalid_markers
    assert "corroded pipe elbow" in llm.last_user


def test_extractive_llm_only_quotes_sources(retriever):
    pipe = RAGPipeline(retriever, ExtractiveLLM(), META, k=3, mode="hybrid")
    ans = pipe.answer("Why did the HF alkylation pipe rupture?")
    assert ans.citations, ans.text
    assert "corroded pipe elbow" in ans.text


def test_evidence_matching_is_fuzzy_but_strict():
    text = "Hydrofluoric acid (HF) was released from the alkylation unit after a corroded pipe elbow ruptured."
    assert evidence_in(text, "released from the alkylation unit after a corroded pipe elbow")
    assert evidence_in(text, "HF was released from the alkylation unit after a corroded pipe elbow ruptured")
    assert not evidence_in(text, "a corroded heat exchanger tube ruptured in the crude unit")


def test_retrieval_metrics(retriever):
    q = EvalQuestion("q", "HF alkylation release", "x", ["plant-b"], ["corroded pipe elbow ruptured"])
    hits = retriever.search(q.question, k=5, mode="hybrid")
    m = retrieval_metrics(q, hits, [1, 3])
    assert m["report_recall@1"] == 1.0 and m["evidence_recall@3"] == 1.0 and m["evidence_mrr"] > 0


def test_clean_claim_strips_markers_and_spacing():
    from psrag.evaluation import clean_claim

    assert clean_claim("The y-strainer failed [S1].") == "The y-strainer failed."
    assert clean_claim("HF [S2][S5] was released , then ignited [S3].") == "HF was released, then ignited."
