# Experiment Log

| Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | What Changed | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Config A (chunk=256, vector-only, no reranker) | 1.00 | 0.65 | 0.53 | 0.93 | Baseline 256-char chunking with dense vector retrieval only | Reject (lower precision on codes/rows and weak refusal calibration) |
| Config B (chunk=512, hybrid + reranker + SQL) | 1.00 | 0.80 | 0.87 | 1.00 | Increased chunk size to 512, added BM25+Vector RRF + CrossEncoder reranker + SQL tool routing | Adopt for production |
