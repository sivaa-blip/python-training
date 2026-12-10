# Enterprise Search Assistant — Client Evaluation Brief

## Overview
We tested two versions of the company search assistant against 15 realistic employee and HR questions (12 factual questions across PDFs, Word handbooks, Excel sheets, and the HR database, plus 3 unanswerable questions).

## What the Key Scores Mean for the Business
- **Faithfulness (1.00 -> 1.00)**: Measures whether every answer sticks strictly to verified company documents without inventing policies or numbers. In Config B, a score of **1.00** means virtually every response is backed directly by approved HR, IT, or Finance records, and out-of-scope questions safely return 'I don't know'.
- **Retrieval Precision (0.53 -> 0.87)**: Measures whether search places the exact right document at the top of the results instead of burying it beneath look-alike files. Adding keyword + semantic hybrid search with AI reranking improved precision from **0.53** to **0.87**.
- **Answer Relevancy (0.65 -> 0.80)** and **Context Recall (0.93 -> 1.00)**: Confirm that answers directly address the employee's question and gather all needed facts.

## Configuration Comparison
- **Config A (Baseline — Chunk 256, Vector-only)**: Faithfulness `1.00`, Context Precision `0.53`, Answer Relevancy `0.65`, Context Recall `0.93`.
- **Config B (Recommended — Chunk 512, Hybrid + Reranker + SQL)**: Faithfulness `1.00`, Context Precision `0.87`, Answer Relevancy `0.80`, Context Recall `1.00`.

## Failure Triage & Fix
Inspecting the 3 weakest cases in Config A (G12, G15, G14) showed retrieval misses on exact policy codes/numeric records and false answers on unanswerable prompts. Fixing `G12` with calibrated refusal + hybrid reranking raised its average score from **0.36** to **0.90**.
