"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion, optional cross-encoder re-rank.

Why hybrid for process safety text?

* **BM25** nails exact technical tokens that embedding models blur: chemical
  names and formulas ("HF", "H2S", "MCMT"), equipment tags, standards
  ("API 581", "NFPA 652"), company names.
* **Dense embeddings** catch paraphrases: "the relief valve lifted" vs
  "overpressure protection activated", "MOC" vs "management of change".
* **RRF** (Cormack et al., 2009) fuses the two *rank lists* without having to
  calibrate BM25 scores against cosine similarities: score = sum 1/(k + rank).
* A **cross-encoder** re-ranker reads (query, passage) jointly and re-orders the
  top ~30 fused candidates; slower per pair but much more precise.

The vector "store" is a normalised NumPy matrix: with ~40k chunks a brute-force
dot product takes milliseconds, so FAISS/Chroma would add dependencies without
benefit at this scale.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

log = logging.getLogger(__name__)

_STOP = set(
    """a an and are as at be been by for from has have in into is it its of on or that the their there these this
    to was were which with what when where who why how did does do not no can could would should will""".split()
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokenizer that keeps formulas/tags like ``h2s``, ``api-581``, ``1.3``."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    """A retrieved chunk with the scores that got it there."""

    chunk: Chunk
    score: float
    sources: dict[str, float] = field(default_factory=dict)  # e.g. {"bm25_rank": 3, "dense_rank": 1, "rerank": 7.2}


class BM25Index:
    """Okapi BM25 over chunk texts."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx if np.isfinite(scores[i]) and scores[i] > 0]


class Embedder:
    """Thin wrapper around a sentence-transformers bi-encoder (runs locally, CPU is fine)."""

    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 64) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    @cached_property
    def model(self):  # lazy: importing torch is slow
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device="cpu")

    def embed_passages(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=show_progress
        ).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0].astype(np.float32)


class DenseIndex:
    """Cosine similarity over a normalised embedding matrix."""

    def __init__(self, embeddings: np.ndarray, embedder: Embedder) -> None:
        self.emb = embeddings
        self.embedder = embedder

    def search(self, query: str, k: int, mask: np.ndarray | None = None) -> list[tuple[int, float]]:
        sims = self.emb @ self.embedder.embed_query(query)
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        k = min(k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx if np.isfinite(sims[i])]


class Reranker:
    """Cross-encoder re-ranker (query, passage) -> relevance score."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.model_name, device="cpu")

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, t) for t in texts], batch_size=32), dtype=np.float32)


def rrf_fuse(ranked_lists: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion of several ranked id lists."""
    scores: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever:
    """BM25 + dense + RRF (+ optional re-rank). ``mode`` selects the ablation."""

    MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
        embedder: Embedder,
        reranker: Reranker | None = None,
        bm25_k: int = 50,
        dense_k: int = 50,
        rrf_k: int = 60,
        rerank_candidates: int = 30,
    ) -> None:
        assert len(chunks) == len(embeddings), "chunks / embeddings out of sync - rebuild the index"
        self.chunks = list(chunks)
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(embeddings, embedder)
        self.reranker = reranker
        self.bm25_k, self.dense_k, self.rrf_k = bm25_k, dense_k, rrf_k
        self.rerank_candidates = rerank_candidates
        self._report_ids = np.array([c.report_id for c in self.chunks])

    def _mask(self, report_filter: Callable[[str], bool] | None) -> np.ndarray | None:
        if report_filter is None:
            return None
        allowed = {r for r in set(self._report_ids) if report_filter(r)}
        return np.isin(self._report_ids, list(allowed))

    def search(
        self, query: str, k: int = 8, mode: str = "hybrid_rerank", report_filter: Callable[[str], bool] | None = None
    ) -> list[Hit]:
        """Return the top-``k`` hits for ``query``."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        mask = self._mask(report_filter)
        if mode == "bm25":
            return [Hit(self.chunks[i], s, {"bm25": s}) for i, s in self.bm25.search(query, k, mask)]
        if mode == "dense":
            return [Hit(self.chunks[i], s, {"dense": s}) for i, s in self.dense.search(query, k, mask)]

        b = self.bm25.search(query, self.bm25_k, mask)
        d = self.dense.search(query, self.dense_k, mask)
        brank = {i: r + 1 for r, (i, _) in enumerate(b)}
        drank = {i: r + 1 for r, (i, _) in enumerate(d)}
        fused = rrf_fuse([[i for i, _ in b], [i for i, _ in d]], self.rrf_k)
        hits = [
            Hit(self.chunks[i], s, {"rrf": s, "bm25_rank": brank.get(i, 0), "dense_rank": drank.get(i, 0)})
            for i, s in fused
        ]
        if mode == "hybrid" or self.reranker is None:
            return hits[:k]
        cands = hits[: self.rerank_candidates]
        scores = self.reranker.score(query, [h.chunk.text for h in cands])
        for h, s in zip(cands, scores):
            h.sources["rerank"] = float(s)
            h.score = float(s)
        return sorted(cands, key=lambda h: -h.score)[:k]


# ---------------------------------------------------------------- persistence


def save_index(chunks: Sequence[Chunk], embeddings: np.ndarray, out_dir: Path, tag: str, model_name: str) -> None:
    """Persist chunks (JSONL) + embeddings (npy) for one chunking strategy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"chunks_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    np.save(out_dir / f"embeddings_{tag}.npy", embeddings)
    (out_dir / f"index_{tag}.json").write_text(json.dumps({"model": model_name, "n_chunks": len(chunks)}))


def load_chunks(out_dir: Path, tag: str) -> list[Chunk]:
    with open(out_dir / f"chunks_{tag}.jsonl", encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh]


def load_retriever(cfg, tag: str | None = None, with_reranker: bool | None = None) -> HybridRetriever:
    """Build a :class:`HybridRetriever` from the persisted index described by ``cfg``."""
    tag = tag or cfg["chunking"]["strategy"]
    out_dir = cfg.path("processed_dir")
    chunks = load_chunks(out_dir, tag)
    emb = np.load(out_dir / f"embeddings_{tag}.npy")
    meta = json.loads((out_dir / f"index_{tag}.json").read_text())
    e = cfg["embeddings"]
    if meta["model"] != e["model"]:
        raise RuntimeError(f"index built with {meta['model']} but config says {e['model']}; rebuild the index")
    r = cfg["retrieval"]
    use_rr = r["rerank"] if with_reranker is None else with_reranker
    return HybridRetriever(
        chunks,
        emb,
        Embedder(e["model"], e["query_prefix"], e["batch_size"]),
        Reranker(r["reranker_model"]) if use_rr else None,
        bm25_k=r["bm25_k"],
        dense_k=r["dense_k"],
        rrf_k=r["rrf_k"],
        rerank_candidates=r["rerank_candidates"],
    )
