"""Shared fixtures: a tiny synthetic corpus and a deterministic fake embedder (no downloads)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from psrag.chunking import Chunk
from psrag.parse import Page
from psrag.retrieval import HybridRetriever


class HashEmbedder:
    """Bag-of-words hashing embedder: deterministic, offline, good enough for unit tests."""

    query_prefix = ""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,").encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts, show_progress=False):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, q):
        return self._vec(q)


@pytest.fixture
def chunks() -> list[Chunk]:
    texts = [
        ("refinery-a", "The isomerization unit raffinate splitter tower was overfilled during startup and liquid hydrocarbon was released from the blowdown drum stack."),
        ("refinery-a", "Fifteen workers were killed in trailers sited near the blowdown drum. Trailer siting was a key finding."),
        ("plant-b", "Hydrofluoric acid (HF) was released from the alkylation unit after a corroded pipe elbow ruptured."),
        ("plant-b", "Management of change was not performed when the heat exchanger bypass was modified."),
        ("dust-c", "A combustible sugar dust explosion propagated through the packing building conveyors."),
    ]
    return [Chunk(f"{r}::s{i:04d}", r, i + 1, i + 1, "", t) for i, (r, t) in enumerate(texts)]


@pytest.fixture
def retriever(chunks) -> HybridRetriever:
    emb = HashEmbedder()
    return HybridRetriever(chunks, emb.embed_passages([c.text for c in chunks]), emb, reranker=None, bm25_k=5, dense_k=5)


@pytest.fixture
def pages() -> list[Page]:
    body = (
        "1 Executive Summary\n\n"
        "On March 23 a series of explosions occurred at the refinery. Fifteen workers were killed.\n\n"
        "2.1 Pressure Relief Systems\n\n"
        + " ".join(["The blowdown drum vented flammable liquid to the atmosphere."] * 30)
        + "\n\nKEY FINDINGS\n\n"
        "Trailers were sited too close to the process unit."
    )
    return [Page("refinery-a", 1, body), Page("refinery-a", 2, "Recommendations follow. " * 40)]
