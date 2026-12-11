| chunking   | retrieval     |   report_recall@5 |   evidence_recall@1 |   evidence_recall@5 |   evidence_recall@8 |   evidence_mrr |
|:-----------|:--------------|------------------:|--------------------:|--------------------:|--------------------:|---------------:|
| fixed      | bm25          |                 1 |               0.13  |               0.435 |               0.543 |          0.27  |
| fixed      | dense         |                 1 |               0.152 |               0.478 |               0.565 |          0.296 |
| fixed      | hybrid        |                 1 |               0.196 |               0.5   |               0.63  |          0.33  |
| fixed      | hybrid_rerank |                 1 |               0.196 |               0.696 |               0.739 |          0.39  |
| structure  | bm25          |                 1 |               0.174 |               0.457 |               0.543 |          0.285 |
| structure  | dense         |                 1 |               0.174 |               0.522 |               0.652 |          0.318 |
| structure  | hybrid        |                 1 |               0.174 |               0.5   |               0.63  |          0.326 |
| structure  | hybrid_rerank |                 1 |               0.326 |               0.652 |               0.739 |          0.439 |