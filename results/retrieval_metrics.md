| chunking   | retrieval     |   report_recall@5 |   evidence_recall@1 |   evidence_recall@5 |   evidence_recall@8 |   evidence_mrr |
|:-----------|:--------------|------------------:|--------------------:|--------------------:|--------------------:|---------------:|
| fixed      | bm25          |                 1 |               0.128 |               0.426 |               0.532 |          0.264 |
| fixed      | dense         |                 1 |               0.149 |               0.489 |               0.574 |          0.297 |
| fixed      | hybrid        |                 1 |               0.191 |               0.489 |               0.638 |          0.326 |
| fixed      | hybrid_rerank |                 1 |               0.191 |               0.702 |               0.745 |          0.386 |
| structure  | bm25          |                 1 |               0.17  |               0.447 |               0.532 |          0.279 |
| structure  | dense         |                 1 |               0.17  |               0.532 |               0.66  |          0.316 |
| structure  | hybrid        |                 1 |               0.17  |               0.489 |               0.638 |          0.322 |
| structure  | hybrid_rerank |                 1 |               0.319 |               0.638 |               0.745 |          0.43  |