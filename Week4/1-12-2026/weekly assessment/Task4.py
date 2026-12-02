from contextlib import closing
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
import pymupdf
from pydantic import BaseModel, Field

try:
    import chromadb  # type: ignore
except ImportError:
    chromadb = None  # type: ignore

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # type: ignore
except ImportError:
    class RecursiveCharacterTextSplitter:  # type: ignore[no-redef]
        def __init__(
            self,
            chunk_size: int = 512,
            chunk_overlap: int = 50,
            separators: list[str] | None = None,
        ) -> None:
            if chunk_overlap >= chunk_size:
                raise ValueError("chunk_overlap must be smaller than chunk_size")
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
            self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

        def split_text(self, text: str) -> list[str]:
            return self._split_recursive(text.strip(), self.separators)

        def _split_recursive(self, text: str, seps: list[str]) -> list[str]:
            if not text:
                return []
            if len(text) <= self.chunk_size:
                return [text]

            sep = seps[0] if seps else ""
            next_seps = seps[1:] if len(seps) > 1 else [""]
            if sep == "":
                step = max(1, self.chunk_size - self.chunk_overlap)
                return [text[i : i + self.chunk_size].strip() for i in range(0, len(text), step) if text[i : i + self.chunk_size].strip()]

            parts = [p.strip() for p in text.split(sep) if p.strip()]
            chunks: list[str] = []
            current = ""
            for part in parts:
                piece = part if not current else f"{current}{sep}{part}"
                if len(piece) <= self.chunk_size:
                    current = piece
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > self.chunk_size:
                        chunks.extend(self._split_recursive(part, next_seps))
                        current = ""
                    else:
                        overlap = current[-self.chunk_overlap :] if self.chunk_overlap and current else ""
                        current = f"{overlap}{sep}{part}".strip() if overlap and len(f"{overlap}{sep}{part}") <= self.chunk_size else part
            if current:
                chunks.append(current)
            return chunks


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "product_manual.pdf"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "yohodesk_manual"
MIN_RELEVANCE_SCORE = 0.22

for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env", BASE_DIR.parent.parent / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def _load_sibling(name: str, *filenames: str):
    for filename in filenames:
        candidate = BASE_DIR / filename
        if candidate.exists():
            spec = importlib.util.spec_from_file_location(name, candidate)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find sibling module: {filenames}")


_task1 = _load_sibling("assessment_task1", "Task_1.py", "Task1.py")
_task3 = _load_sibling("assessment_task3", "Task3.py", "Task_3.py")

MANUAL_PAGES: list[tuple[str, str]] = [
    (
        "1. Product Overview & Subscription Plans",
        "YohoDesk Pro is a cloud customer support and ticketing platform for SaaS teams. "
        "The Starter plan costs USD 19 per agent per month and supports up to 5 agents. "
        "The Growth plan costs USD 49 per agent per month and supports up to 25 agents with custom ticket fields. "
        "The Premium plan costs USD 89 per agent per month, includes unlimited automation rules, and guarantees a 99.9% uptime SLA. "
        "The Enterprise plan offers custom annual pricing, a dedicated VPC deployment, and a 99.99% uptime SLA.",
    ),
    (
        "2. Workspace Setup & Single Sign-On (SSO)",
        "Workspace administrators configure custom support domains using a CNAME DNS record pointing to custom.yohodesk.com. "
        "Single Sign-On via SAML 2.0 and OpenID Connect (OIDC) is available on Premium and Enterprise plans. "
        "Supported identity providers include Okta, Azure AD, and Google Workspace. "
        "The maximum file attachment size per ticket reply is 25 MB across all paid plans.",
    ),
    (
        "3. Ticket Routing & SLA Policies",
        "Support tickets are assigned priority levels P1 (Urgent), P2 (High), P3 (Normal), and P4 (Low). "
        "The P1 Urgent first-response SLA target is 15 minutes on Enterprise and 30 minutes on Premium. "
        "Round-robin routing distributes incoming tickets evenly among online agents in the selected queue. "
        "SLA breach alerts notify team leads 10 minutes before the target deadline.",
    ),
    (
        "4. REST API & Webhook Rate Limits",
        "API rate limits are 120 requests per minute on Starter, 600 requests per minute on Growth and Premium, "
        "and 2,000 requests per minute on Enterprise. "
        "Webhook payloads are signed with HMAC-SHA256 using the X-Yoho-Signature HTTP header. "
        "Failed webhook deliveries retry up to 5 times with exponential backoff over 2 hours.",
    ),
    (
        "5. Billing, Invoices & Refund Policy",
        "Subscriptions support monthly or annual billing cycles, and annual billing includes a 15% discount. "
        "Companies can add their VAT or GST tax ID under Billing Settings -> Tax Details so it appears on PDF invoices. "
        "Full refunds are granted within 14 calendar days of initial annual plan purchase if requested via support. "
        "Failed credit card renewals trigger automatic retry attempts on days 1, 3, and 7.",
    ),
    (
        "6. Data Retention, Backups & Exports",
        "Ticket history and attachments are retained for 7 years on Enterprise and 3 years on Starter, Growth, and Premium. "
        "Automated encrypted daily backups run at 02:00 UTC across multi-region object storage. "
        "Administrators can export up to 100,000 ticket records per job in CSV or JSON format.",
    ),
    (
        "7. Security, Encryption & Two-Factor Authentication",
        "All customer data in YohoDesk Pro is encrypted at rest using AES-256 and in transit using TLS 1.3. "
        "Two-Factor Authentication (2FA) supports TOTP authenticator apps and hardware FIDO2 security keys. "
        "Immutable audit logs record all admin permission changes, exports, and API key creations for 365 days. "
        "YohoDesk Pro completes annual SOC 2 Type II independent security audits.",
    ),
    (
        "8. Third-Party Integrations",
        "Native integrations are included for Slack, Jira, GitHub, and Salesforce. "
        "The Slack integration posts P1 and P2 ticket escalations automatically to #support-alerts. "
        "The Jira integration lets agents link a support ticket to an engineering bug and track its sprint status. "
        "The GitHub integration displays linked pull request merge status inside the agent sidebar.",
    ),
    (
        "9. Troubleshooting Common Error Codes",
        "HTTP 429 Too Many Requests means the workspace exceeded its API rate limit; inspect the Retry-After header before retrying. "
        "HTTP 502 Bad Gateway on webhooks occurs when the receiving endpoint fails TLS verification or times out after 10 seconds. "
        "HTTP 403 Forbidden indicates the bearer token lacks the required read or write scope.",
    ),
    (
        "10. Support Channels & Maintenance Windows",
        "Live chat and phone support operate 24/7 for Premium and Enterprise customers, and Monday through Friday 9 AM to 6 PM IST for Starter and Growth. "
        "Scheduled platform maintenance windows occur on the first Sunday of every month from 01:00 to 03:00 UTC. "
        "Incident status updates are published in real time at status.yohodesk.com.",
    ),
]


def ensure_product_manual_pdf(pdf_path: Path = PDF_PATH) -> Path:
    if pdf_path.exists():
        return pdf_path
    doc = pymupdf.open()
    for title, body in MANUAL_PAGES:
        page = doc.new_page()
        page.insert_text((50, 60), f"YohoDesk Pro Product Manual\n\n{title}", fontsize=15)
        rect = pymupdf.Rect(50, 130, 545, 760)
        page.insert_textbox(rect, body, fontsize=11, lineheight=1.4)
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def _get_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def _local_embedding(text: str, dim: int = 512) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                t_idx = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16) % dim
                vec[t_idx] += 0.35
    for a, b in zip(tokens, tokens[1:]):
        bi = f"{a}_{b}"
        b_idx = int(hashlib.md5(bi.encode("utf-8")).hexdigest(), 16) % dim
        vec[b_idx] += 1.25
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = _get_client()
    if client is not None:
        try:
            vectors: list[list[float]] = []
            for start in range(0, len(texts), 50):
                resp = client.models.embed_content(model=EMBED_MODEL, contents=texts[start : start + 50])
                for emb in resp.embeddings or []:
                    vectors.append(list(emb.values))
            if len(vectors) == len(texts):
                return vectors
        except Exception:
            pass
    return [_local_embedding(t) for t in texts]


class LocalChromaCollection:
    def __init__(self, db_path: Path, name: str) -> None:
        self.db_path = db_path
        self.name = name
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chroma_chunks (
                    collection_name TEXT NOT NULL,
                    id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    PRIMARY KEY (collection_name, id)
                )
                """
            )
            conn.commit()

    def count(self) -> int:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM chroma_chunks WHERE collection_name = ?",
                (self.name,),
            ).fetchone()
            return int(row[0]) if row else 0

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        rows = [
            (self.name, cid, doc, json.dumps(meta), json.dumps(emb))
            for cid, doc, meta, emb in zip(ids, documents, metadatas, embeddings)
        ]
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chroma_chunks
                (collection_name, id, document, metadata_json, embedding_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def query(self, query_embeddings: list[list[float]], n_results: int = 3) -> dict[str, Any]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT id, document, metadata_json, embedding_json FROM chroma_chunks WHERE collection_name = ?",
                (self.name,),
            ).fetchall()

        q_vec = np.array(query_embeddings[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec)) or 1.0
        scored: list[tuple[float, str, str, dict[str, Any]]] = []
        for cid, doc, meta_raw, emb_raw in rows:
            vec = np.array(json.loads(emb_raw), dtype=np.float32)
            v_norm = float(np.linalg.norm(vec)) or 1.0
            sim = float(np.dot(q_vec, vec) / (q_norm * v_norm))
            scored.append((max(0.0, 1.0 - sim), cid, doc, json.loads(meta_raw)))

        scored.sort(key=lambda x: x[0])
        top = scored[:n_results]
        return {
            "ids": [[item[1] for item in top]],
            "documents": [[item[2] for item in top]],
            "metadatas": [[item[3] for item in top]],
            "distances": [[item[0] for item in top]],
        }


def get_chroma_collection(persist_dir: Path = CHROMA_DIR, name: str = COLLECTION_NAME):
    persist_dir.mkdir(parents=True, exist_ok=True)
    if chromadb is not None:
        client = chromadb.PersistentClient(path=str(persist_dir))
        return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    return LocalChromaCollection(persist_dir / "chroma.sqlite3", name=name)


def index_product_manual() -> int:
    pdf_path = ensure_product_manual_pdf()
    collection = get_chroma_collection()
    if collection.count() > 0:
        return collection.count()

    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []

    pdf = pymupdf.open(str(pdf_path))
    try:
        for page_idx in range(len(pdf)):
            page_num = page_idx + 1
            text = (pdf[page_idx].get_text() or "").strip()
            for chunk_idx, chunk in enumerate(splitter.split_text(text)):
                ids.append(f"manual_p{page_num}_c{chunk_idx}")
                docs.append(chunk)
                metas.append({"source": pdf_path.name, "page": page_num})
    finally:
        pdf.close()

    embeddings = embed_texts(docs)
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    return len(docs)


def retrieve_top_k(query: str, k: int = 3, *, hybrid_rerank: bool = True) -> list[dict[str, Any]]:
    index_product_manual()
    collection = get_chroma_collection()
    q_emb = embed_texts([query])
    fetch_k = max(k, 6) if hybrid_rerank else k
    res = collection.query(query_embeddings=q_emb, n_results=fetch_k)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    q_words = _keywords(query)
    hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        vec_score = max(0.0, 1.0 - float(dist))
        if hybrid_rerank and q_words:
            d_words = _keywords(doc)
            lex_hits = sum(
                1 for qw in q_words if any(dw.startswith(qw[:4]) or qw.startswith(dw[:4]) for dw in d_words)
            )
            lex_score = lex_hits / len(q_words)
            score = 0.6 * vec_score + 0.4 * lex_score
        else:
            score = vec_score
        hits.append({"text": doc, "page": int(meta["page"]), "score": round(score, 4)})
    if hybrid_rerank:
        hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]


ANTI_HALLUCINATION_PROMPT = (
    "You are a strict product manual support assistant.\n"
    "Rules:\n"
    "1. Answer ONLY using facts explicitly stated in the Context below.\n"
    "2. Do NOT guess, extrapolate, or use outside knowledge.\n"
    "3. If the Context does not contain the answer, respond with exactly: I don't know.\n"
    "4. Keep answers concise (1-2 sentences).\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

PERMISSIVE_BASELINE_PROMPT = (
    "Answer the user's question concisely using the context if helpful.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "in", "is", "it", "many", "much", "of", "on", "or", "per", "the", "to",
    "what", "when", "where", "which", "who", "will", "with", "long",
    "yohodesk", "pro", "company", "customer", "customers", "manual",
}


def _keywords(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in STOPWORDS}


def _offline_rag_generate(question: str, hits: list[dict[str, Any]], strict: bool) -> tuple[str, list[dict[str, int]]]:
    if not hits:
        return "I don't know.", []

    q_words = _keywords(question)
    best_sent = ""
    best_page = hits[0]["page"]
    best_overlap = 0.0

    for hit in hits:
        for sent in re.split(r"(?<=[.!?])\s+", hit["text"].replace("\n", " ")):
            s_words = _keywords(sent)
            if not q_words or not s_words:
                continue
            matched = sum(1 for qw in q_words if any(sw.startswith(qw[:4]) or qw.startswith(sw[:4]) for sw in s_words))
            overlap = matched / len(q_words)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sent = sent.strip()
                best_page = hit["page"]

    if not strict:
        fallback_sent = best_sent or hits[0]["text"].split(".")[0].strip()
        return fallback_sent, [{"page": best_page}]

    if hits[0]["score"] < MIN_RELEVANCE_SCORE or best_overlap < 0.45:
        return "I don't know.", []

    return best_sent, [{"page": best_page}]


def answer_question(question: str, *, strict: bool = True, min_score: float = MIN_RELEVANCE_SCORE) -> dict[str, Any]:
    hits = retrieve_top_k(question, k=3, hybrid_rerank=strict)
    if strict and (not hits or hits[0]["score"] < min_score):
        return {"answer": "I don't know.", "sources": [], "hits": hits}

    client = _get_client()
    if client is None:
        ans, sources = _offline_rag_generate(question, hits, strict=strict)
        return {"answer": ans, "sources": sources, "hits": hits}

    context = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
    template = ANTI_HALLUCINATION_PROMPT if strict else PERMISSIVE_BASELINE_PROMPT
    prompt = template.format(context=context, question=question)
    config = types.GenerateContentConfig(temperature=0)
    for attempt in range(1, 3):
        try:
            resp = client.models.generate_content(model=DEFAULT_MODEL, contents=prompt, config=config)
            ans = (resp.text or "").strip() or "I don't know."
            break
        except (TimeoutError, genai_errors.APIError):
            if attempt == 1:
                time.sleep(1.5)
                continue
            raise

    if "i don't know" in ans.lower():
        return {"answer": "I don't know.", "sources": [], "hits": hits}
    seen_pages: list[int] = []
    for h in hits:
        if h["page"] not in seen_pages:
            seen_pages.append(h["page"])
    return {"answer": ans, "sources": [{"page": p} for p in seen_pages[:1]], "hits": hits}


def search_product_manual(query: str) -> dict[str, Any]:
    res = answer_question(query, strict=True)
    return {"ok": True, "answer": res["answer"], "sources": res["sources"]}


CHAT_TOOL_DECLARATIONS = [
    *_task3.TOOL_DECLARATIONS,
    types.FunctionDeclaration(
        name="search_product_manual",
        description="Search the YohoDesk Pro product manual PDF for product features, security, SLA, API limits, or troubleshooting.",
        parameters_json_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Product question to search in the manual."}},
            "required": ["query"],
        },
    ),
]

CHAT_TOOL_REGISTRY = {
    **_task3.TOOL_REGISTRY,
    "search_product_manual": search_product_manual,
}


def run_chat(message: str) -> dict[str, Any]:
    client = _get_client()
    if client is None:
        tools_used: list[str] = []
        parts: list[str] = []
        sources: list[dict[str, int]] = []

        if re.search(r"customer\s*#?\d+|order\s*#?\d+", message, flags=re.IGNORECASE):
            tool_res = _task3._offline_ask(message)
            tools_used.extend(tool_res["tools_called"])
            if tool_res["tools_called"]:
                parts.append(tool_res["answer"])

        manual_keywords = ("encryption", "2fa", "sla", "webhook", "api", "rate limit", "backup", "refund", "sso", "429", "502", "maintenance", "audit")
        if not tools_used or any(k in message.lower() for k in manual_keywords):
            rag_res = search_product_manual(message)
            if rag_res["answer"] != "I don't know." or not tools_used:
                tools_used.append("search_product_manual")
                parts.append(rag_res["answer"])
                sources.extend(rag_res["sources"])

        return {"answer": " ".join(parts).strip(), "tools_used": tools_used, "sources": sources}

    tools = [types.Tool(function_declarations=CHAT_TOOL_DECLARATIONS)]
    config = types.GenerateContentConfig(
        temperature=0,
        tools=tools,
        system_instruction=(
            "You are YohoDesk Support Assistant. Decide whether to call customer/order tools "
            "(get_customer, get_order_status), search_product_manual for product documentation questions, "
            "or combine both. Answer strictly from tool outputs and say 'I don't know.' when manual context lacks the answer."
        ),
    )
    contents: list[types.Content] = [types.Content(role="user", parts=[types.Part.from_text(text=message)])]
    tools_used: list[str] = []
    sources: list[dict[str, int]] = []

    for _ in range(6):
        resp = client.models.generate_content(model=DEFAULT_MODEL, contents=contents, config=config)
        fn_calls = getattr(resp, "function_calls", None) or []
        if not fn_calls:
            return {"answer": (resp.text or "").strip(), "tools_used": tools_used, "sources": sources}

        contents.append(resp.candidates[0].content)
        fn_parts: list[types.Part] = []
        for fc in fn_calls:
            args = dict(fc.args or {})
            fn = CHAT_TOOL_REGISTRY.get(fc.name)
            result = fn(**args) if fn else {"ok": False, "error": f"Unknown tool '{fc.name}'."}
            tools_used.append(f"{fc.name}({', '.join(str(v) for v in args.values())})")
            if fc.name == "search_product_manual" and result.get("sources"):
                sources.extend(result["sources"])
            fn_parts.append(types.Part.from_function_response(name=fc.name, response=result))
        contents.append(types.Content(role="user", parts=fn_parts))

    return {"answer": "Unable to complete chat request.", "tools_used": tools_used, "sources": sources}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


class AskResponse(BaseModel):
    answer: str
    sources: list[dict[str, int]]


class ClassifyRequest(BaseModel):
    ticket: str = Field(..., min_length=1)


class ClassifyResponse(BaseModel):
    category: str
    prompt_version: str = "v2"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str]
    sources: list[dict[str, int]]


app = FastAPI(title="Mini Support Assistant API", version="1.0.0")


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    res = answer_question(req.question, strict=True)
    return AskResponse(answer=res["answer"], sources=res["sources"])


@app.post("/classify", response_model=ClassifyResponse)
def classify_endpoint(req: ClassifyRequest) -> ClassifyResponse:
    category = _task1.classify_ticket(req.ticket, version="v2")
    return ClassifyResponse(category=category, prompt_version="v2")


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    res = run_chat(req.message)
    return ChatResponse(**res)


TEST_QUESTIONS: list[tuple[str, bool, int | None]] = [
    ("What encryption standards does YohoDesk Pro use for data at rest and in transit?", True, 7),
    ("How many days are immutable audit logs retained?", True, 7),
    ("What is the API rate limit on the Enterprise plan?", True, 4),
    ("How many days do customers have for a full refund on annual plans?", True, 5),
    ("What is the maximum file attachment size per ticket reply?", True, 2),
    ("When do scheduled maintenance windows occur?", True, 10),
    ("What is the CEO's personal phone number?", False, None),
    ("Does YohoDesk Pro include free hardware laptops for customers?", False, None),
    ("What is the WiFi password for the Tokyo office?", False, None),
    ("Which football team won the 2025 company championship?", False, None),
]


def run_failure_analysis_demo() -> None:
    print("\n=== Failure Analysis (Baseline vs Fixed Pipeline) ===")
    baseline_wrong = 0
    for q, answerable, expected_page in TEST_QUESTIONS:
        res = answer_question(q, strict=False, min_score=0.0)
        retrieved_pages = [h["page"] for h in res["hits"]]
        is_idk = "i don't know" in res["answer"].lower()
        ok = (not is_idk and expected_page in retrieved_pages) if answerable else is_idk
        if not ok:
            baseline_wrong += 1
            if answerable and expected_page not in retrieved_pages:
                kind = "retrieval_failure"
            else:
                kind = "generation_failure"
            print(f"  [Baseline WRONG - {kind}] Q: {q} -> A: {res['answer']}")

    print(f"Baseline wrong answers: {baseline_wrong}/{len(TEST_QUESTIONS)}")
    print("Applied fix: hybrid vector+lexical reranking + relevance threshold (MIN_RELEVANCE_SCORE=0.22) + strict anti-hallucination prompt.")


def main() -> None:
    _task3.init_orders_db()
    chunk_count = index_product_manual()
    print(f"Indexed {PDF_PATH.name} into Chroma ({chunk_count} chunks, chunk_size=512, overlap=50).")

    run_failure_analysis_demo()

    client = TestClient(app)
    print("\n=== POST /ask (6 Answerable + 4 Unanswerable) ===")
    passed = 0
    for q, answerable, expected_page in TEST_QUESTIONS:
        resp = client.post("/ask", json={"question": q})
        data = resp.json()
        is_idk = data["answer"].strip().lower().rstrip(".") == "i don't know"
        pages = [s["page"] for s in data["sources"]]
        ok = (not is_idk and expected_page in pages) if answerable else is_idk
        if ok:
            passed += 1
        tag = "Answerable" if answerable else "Unanswerable"
        print(f"[{tag}] Q: {q}\n  -> {json.dumps(data)}")
    print(f"Fixed RAG accuracy: {passed}/{len(TEST_QUESTIONS)}")

    print("\n=== POST /classify ===")
    for ticket in [
        "My card was declined even though I just updated my billing email",
        "Our webhook endpoint keeps receiving 502 Bad Gateway responses",
    ]:
        r = client.post("/classify", json={"ticket": ticket})
        print(f"Ticket: {ticket}\n  -> {r.json()}")

    print("\n=== POST /chat (Tools + RAG) ===")
    for msg in [
        "Which plan is customer 2 on and where is order 1042?",
        "Does YohoDesk Pro support 2FA and AES-256 encryption?",
        "What plan is customer 2 on, and what is the Enterprise API rate limit?",
    ]:
        r = client.post("/chat", json={"message": msg})
        print(f"User: {msg}\n  -> {json.dumps(r.json())}")


if __name__ == "__main__":
    main()
