import pytest

from psrag.retrieval import rrf_fuse, tokenize


def test_tokenize_keeps_technical_tokens():
    toks = tokenize("H2S and HF released; API-581 section 4.2 of the MOC")
    assert {"h2s", "hf", "api-581", "4.2", "moc"} <= set(toks)
    assert "the" not in toks


def test_rrf_fuse_rewards_agreement():
    fused = dict(rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60))
    assert fused[1] > fused[2] and fused[3] > fused[4]
    assert max(fused, key=fused.get) == 1


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_modes_find_hf_chunk(retriever, mode):
    hits = retriever.search("hydrofluoric acid HF alkylation release", k=3, mode=mode)
    assert hits and hits[0].chunk.report_id == "plant-b"


def test_report_filter(retriever):
    hits = retriever.search("explosion", k=5, mode="hybrid", report_filter=lambda r: r == "dust-c")
    assert hits and {h.chunk.report_id for h in hits} == {"dust-c"}


def test_bad_mode(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")
