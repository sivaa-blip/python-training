from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import Task1


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_STORE_PATH = BASE_DIR / "chunks_store.json"
EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS]


def load_chunks(store_path: Path = CHUNKS_STORE_PATH) -> list[dict[str, Any]]:
    if not store_path.exists():
        sources = Task1.ensure_sample_sources()
        Task1.ingest_files(sources, store_path=store_path)
    return json.loads(store_path.read_text(encoding="utf-8"))


class HybridSearchEngine:
    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        embed_model_name: str = EMBED_MODEL,
        rerank_model_name: str = RERANK_MODEL,
    ) -> None:
        self.chunks = chunks if chunks is not None else load_chunks()
        self.tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.embedder = SentenceTransformer(embed_model_name, local_files_only=True)
        self.chunk_embeddings = self.embedder.encode(
            [c["text"] for c in self.chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.reranker = CrossEncoder(rerank_model_name, local_files_only=True)

    def _allowed_indices(self, role: str | None) -> list[int]:
        if role is None:
            return list(range(len(self.chunks)))
        return [
            idx
            for idx, chunk in enumerate(self.chunks)
            if role in chunk.get("allowed_roles", ["employee", "hr"])
        ]

    def bm25_search(self, query: str, top_k: int = 10, role: str | None = None) -> list[dict[str, Any]]:
        allowed = self._allowed_indices(role)
        if not allowed:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(allowed, key=lambda i: float(scores[i]), reverse=True)[:top_k]
        return [{**self.chunks[i], "score": float(scores[i]), "_idx": i} for i in ranked]

    def vector_search(self, query: str, top_k: int = 10, role: str | None = None) -> list[dict[str, Any]]:
        allowed = self._allowed_indices(role)
        if not allowed:
            return []
        q_emb = self.embedder.encode(query, normalize_embeddings=True, show_progress_bar=False)
        sims = np.dot(self.chunk_embeddings, q_emb)
        ranked = sorted(allowed, key=lambda i: float(sims[i]), reverse=True)[:top_k]
        return [{**self.chunks[i], "score": float(sims[i]), "_idx": i} for i in ranked]

    def hybrid_search(
        self,
        query: str,
        top_k: int = 20,
        rrf_k: int = 60,
        pool_k: int = 20,
        role: str | None = None,
    ) -> list[dict[str, Any]]:
        bm25_hits = self.bm25_search(query, top_k=pool_k, role=role)
        vec_hits = self.vector_search(query, top_k=pool_k, role=role)

        rrf_scores: dict[int, float] = defaultdict(float)
        for rank, item in enumerate(bm25_hits, start=1):
            rrf_scores[item["_idx"]] += 1.0 / (rrf_k + rank)
        for rank, item in enumerate(vec_hits, start=1):
            rrf_scores[item["_idx"]] += 1.0 / (rrf_k + rank)

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        return [{**self.chunks[i], "score": float(rrf_scores[i]), "_idx": i} for i in ranked_indices]

    def rerank_search(
        self,
        query: str,
        pool_k: int = 20,
        top_k: int = 5,
        role: str | None = None,
    ) -> list[dict[str, Any]]:
        candidates = self.hybrid_search(query, top_k=pool_k, pool_k=pool_k, role=role)
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        reranked = []
        for cand, score in zip(candidates, scores):
            item = dict(cand)
            item["rerank_score"] = float(score)
            item["score"] = float(score)
            reranked.append(item)
        reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_k]


def hybrid_search(
    engine: HybridSearchEngine,
    query: str,
    top_k: int = 20,
    rrf_k: int = 60,
    role: str | None = None,
) -> list[dict[str, Any]]:
    return engine.hybrid_search(query=query, top_k=top_k, rrf_k=rrf_k, role=role)


TEST_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q1",
        "type": "exact_code",
        "question": "What are the rules in HR-204?",
        "expected_terms": ["hr-204", "two days per week"],
    },
    {
        "id": "Q2",
        "type": "exact_code",
        "question": "What does SEC-101 require?",
        "expected_terms": ["sec-101", "multi-factor authentication"],
    },
    {
        "id": "Q3",
        "type": "exact_code",
        "question": "What is the claim deadline under FIN-205?",
        "expected_terms": ["fin-205", "30 calendar days"],
    },
    {
        "id": "Q4",
        "type": "exact_code",
        "question": "What is covered by code BEN-302?",
        "expected_terms": ["ben-302", "broadband"],
    },
    {
        "id": "Q5",
        "type": "exact_code",
        "question": "How many leave days does EMP-104 have left?",
        "expected_terms": ["emp-104", "sneha iyer"],
    },
    {
        "id": "Q6",
        "type": "exact_code",
        "question": "What is the budget under LND-112?",
        "expected_terms": ["lnd-112", "25,000"],
    },
    {
        "id": "Q7",
        "type": "meaning",
        "question": "How far ahead must a staff member give notice before leaving after confirmation?",
        "expected_terms": ["60 calendar days", "notice period"],
    },
    {
        "id": "Q8",
        "type": "meaning",
        "question": "How quickly should an employee alert security about a suspicious email?",
        "expected_terms": ["phishing", "1 hour"],
    },
    {
        "id": "Q9",
        "type": "meaning",
        "question": "Who signs off on out-of-cycle pay raises?",
        "expected_terms": ["cfo", "hr director"],
    },
    {
        "id": "Q10",
        "type": "meaning",
        "question": "How much can employees spend on yearly medical checkups?",
        "expected_terms": ["3,000", "preventive health"],
    },
]


def is_hit_at_3(results: list[dict[str, Any]], expected_terms: list[str]) -> bool:
    for item in results[:3]:
        lower = item["text"].lower()
        if all(term.lower() in lower for term in expected_terms):
            return True
    return False


def main() -> None:
    engine = HybridSearchEngine()
    counts = {"bm25": 0, "vector": 0, "hybrid": 0, "hybrid_rerank": 0}

    print(f"Loaded {len(engine.chunks)} chunks for BM25 + Vector + Cross-Encoder evaluation\n")
    for item in TEST_QUESTIONS:
        q = item["question"]
        terms = item["expected_terms"]

        r_bm25 = engine.bm25_search(q, top_k=3)
        r_vec = engine.vector_search(q, top_k=3)
        r_hyb = hybrid_search(engine, q, top_k=20)
        r_rerank = engine.rerank_search(q, pool_k=20, top_k=5)

        h_b = is_hit_at_3(r_bm25, terms)
        h_v = is_hit_at_3(r_vec, terms)
        h_h = is_hit_at_3(r_hyb, terms)
        h_r = is_hit_at_3(r_rerank, terms)

        counts["bm25"] += int(h_b)
        counts["vector"] += int(h_v)
        counts["hybrid"] += int(h_h)
        counts["hybrid_rerank"] += int(h_r)

        print(
            f"{item['id']} [{item['type']}]: "
            f"BM25={'HIT' if h_b else 'MISS'} | "
            f"Vec={'HIT' if h_v else 'MISS'} | "
            f"Hybrid={'HIT' if h_h else 'MISS'} | "
            f"Rerank={'HIT' if h_r else 'MISS'} -> {q}"
        )

    total = len(TEST_QUESTIONS)
    print(
        f"\nHit rate @3: "
        f"BM25 {counts['bm25']}/{total} | "
        f"Vector {counts['vector']}/{total} | "
        f"Hybrid {counts['hybrid']}/{total} | "
        f"Hybrid + rerank {counts['hybrid_rerank']}/{total}"
    )


if __name__ == "__main__":
    main()
