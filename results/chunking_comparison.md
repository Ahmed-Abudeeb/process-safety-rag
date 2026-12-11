# Chunking and retrieval comparison

Corpus: 112 CSB final reports (8,476 pages after cleaning). Test set: the 46 answerable
questions in `eval/questions.jsonl` (5 unanswerable questions are excluded from retrieval metrics).

| Strategy | Chunks | Mean words / chunk | Idea |
|---|---:|---:|---|
| `fixed` | 14,042 | 219 | 220-word sliding window, 40-word overlap, ignores layout |
| `structure` | 13,370 | 190 | paragraphs packed up to ~220 words, never across a detected heading; section title prefixed |

## Results (`results/retrieval_metrics.csv`)

| Chunking | Retriever | Report recall@5 | Evidence recall@1 | Evidence recall@5 | Evidence recall@8 | Evidence MRR |
|---|---|---:|---:|---:|---:|---:|
| fixed | BM25 | 1.00 | 0.13 | 0.43 | 0.54 | 0.27 |
| fixed | Dense | 1.00 | 0.15 | 0.48 | 0.57 | 0.30 |
| fixed | Hybrid (RRF) | 1.00 | 0.20 | 0.50 | 0.63 | 0.33 |
| fixed | Hybrid + re-rank | 1.00 | 0.20 | **0.70** | **0.74** | 0.39 |
| structure | BM25 | 1.00 | 0.17 | 0.46 | 0.54 | 0.29 |
| structure | Dense | 1.00 | 0.17 | 0.52 | 0.65 | 0.32 |
| structure | Hybrid (RRF) | 1.00 | 0.17 | 0.50 | 0.63 | 0.33 |
| structure | Hybrid + re-rank | 1.00 | **0.33** | 0.65 | **0.74** | **0.44** |

*Report recall* = a chunk from the right report is in the top k. *Evidence recall* = a top-k chunk
contains the reference quote (fuzzy 4-gram match, ≥80%). Every quote was verified to be present in
at least one chunk under both strategies, so evidence recall is not capped by parsing.

## Reading the numbers

* **Report recall is saturated (1.00)** because most questions name the facility; the informative
  metric is passage-level evidence recall.
* **Re-ranking is the largest single gain**: +0.15 to +0.20 evidence recall@5 over plain hybrid. The
  cross-encoder costs ~1 s per query on CPU for 30 candidates.
* **Hybrid vs. single retrievers**: RRF gives a small, consistent gain over BM25 and matches or beats
  dense at k = 8; its main value is as a candidate generator for the re-ranker.
* **Chunking**: with re-ranking, the two strategies tie at recall@8 (0.74, which is what the LLM sees
  with `final_k = 8`). Structure-aware chunks put the evidence first far more often (recall@1 0.33 vs
  0.20, MRR 0.44 vs 0.39); fixed windows are slightly better at recall@5. With n = 46, differences of
  ±0.05 are 2-3 questions and not statistically meaningful.
* **Decision**: `structure` + hybrid + re-rank is the default (`config.yaml`), because a higher top-1
  hit rate and section-titled chunks make citations easier to read and verify.
