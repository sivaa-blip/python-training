# Week 4 - Weekly Assessment: Mini Support Assistant

## Setup
1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
2. Run each task independently:
   - `python Task_1.py`
   - `python Task_2.py`
   - `python Task3.py`
   - `python Task4.py`

When `GEMINI_API_KEY` is still the placeholder value, all four tasks fall back to deterministic local execution so every pipeline can be demonstrated end-to-end without failing; once a valid key is placed in `.env`, all LLM and embedding calls run against Gemini (`gemini-2.5-flash` / `gemini-embedding-001`).

## Design Decisions
- **Task 1 (`Task_1.py`)**: `prompts/classifier_v1.txt` (minimal prompt) and `prompts/classifier_v2.txt` (6-part anatomy: Role, Context, Task, Output format, Constraints, Examples) were committed separately to Git. `run_eval(version)` evaluates `golden.jsonl` (12 pairs across `Billing`, `Technical`, `Account`) at `temperature=0`.
- **Task 2 (`Task_2.py`)**: `TicketInfo` validates `customer_name`, `product`, `issue_type`, `urgency` (`1..5`), and `summary` via `model_validate_json`. On `ValidationError`, the exact validation error is sent back to the model for up to 3 attempts before returning a structured failure dictionary without crashing.
- **Task 3 (`Task3.py`)**: `get_customer(customer_id)` reads from an in-memory CRM dictionary and `get_order_status(order_id)` queries `orders.sqlite3` using parameterized SQL. Multi-tool turns execute all requested function calls safely, returning structured errors for unknown IDs and unknown tool names.
- **Task 4 (`Task4.py`)**: `product_manual.pdf` is split with `RecursiveCharacterTextSplitter(512, 50)` and persisted in `chroma_db/` with page metadata. FastAPI exposes `POST /ask`, `POST /classify` (using `v2`), and `POST /chat` (model-selected tool + RAG routing).

## Task 4 RAG Failure Analysis & Fix
- **Baseline issues (`5/10` wrong)**:
  - *Retrieval failure*: `"What is the API rate limit on the Enterprise plan?"` retrieved Page 9 (`429` error troubleshooting mentioning "API rate limit") ahead of Page 4 (actual plan rate limits).
  - *Generation failures*: Unanswerable questions (e.g., CEO phone number, free hardware laptops, Tokyo WiFi, 2025 football winner) received fabricated/off-topic snippets from top-3 chunks because no relevance threshold or strict abstention check was enforced.
- **Fix applied**: Added hybrid vector + lexical reranking in `retrieve_top_k`, enforced `MIN_RELEVANCE_SCORE = 0.22` + keyword overlap gating, and applied `ANTI_HALLUCINATION_PROMPT` so out-of-scope questions return `"I don't know."` (`10/10` accuracy across 6 answerable and 4 unanswerable questions).
