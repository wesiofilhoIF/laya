from __future__ import annotations

import hashlib
import sys
from collections import Counter

from .config import SETTINGS
from .document_loader import Document
from .privacy import redact_sensitive

ROOT = SETTINGS.rag_root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_core.adapters import LlamaCppEmbedder, QdrantVectorStore


def _candidate_id(query_id: str, path: str, text: str) -> str:
    text_sha = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{query_id}\0{path}\0{text_sha}".encode()).hexdigest()[:24]


def mine_candidates(queries: list[dict], documents: list[Document], limit: int | None = None) -> list[dict]:
    embedder = LlamaCppEmbedder(SETTINGS.embedding_url)
    vector_store = QdrantVectorStore(url=SETTINGS.qdrant_url, collection_name=SETTINGS.qdrant_collection)
    known = {doc.path: doc for doc in documents}
    output: list[dict] = []
    max_candidates = limit or SETTINGS.max_candidates_per_query
    for query_record in queries:
        vector = embedder.embed(query_record["query"])
        if vector is None:
            raise RuntimeError("embedding service returned no valid 768-dimensional vector; no candidates were fabricated")
        retrieved = vector_store.search(vector, filters=None, limit=SETTINGS.retrieve_limit, score_threshold=0.0)
        candidates: list[dict] = []
        # Add the originating evidence as a candidate, but do not assign it a label.
        source_path = query_record["source_path"]
        candidates.append({
            "path": source_path,
            "title": query_record["source_title"],
            "area": query_record["source_area"],
            "tags": query_record["source_tags"],
            "text": query_record["source_chunk"],
            "score": None,
            "rank": 0,
            "candidate_kind": "source_evidence",
        })
        per_path = Counter({source_path: 1})
        seen_text: set[str] = {" ".join(query_record["source_chunk"].split()).casefold()}
        for rank, item in enumerate(retrieved, start=1):
            path = str(item.get("path") or "")
            doc = known.get(path)
            text = redact_sensitive(str(item.get("text") or ""))[:1200]
            if not doc or not text or per_path[path] >= 2:
                continue
            text_key = " ".join(text.split()).casefold()
            if text_key in seen_text:
                continue
            per_path[path] += 1
            seen_text.add(text_key)
            candidates.append({
                "path": path,
                "title": doc.title,
                "area": doc.area,
                "tags": list(doc.tags),
                "text": text,
                "score": item.get("score"),
                "rank": rank,
                "candidate_kind": "qdrant_candidate",
            })
            if len(candidates) >= max_candidates:
                break
        for candidate in candidates:
            output.append({
                "candidate_id": _candidate_id(query_record["query_id"], candidate["path"], candidate["text"]),
                **query_record,
                "candidate_path": candidate["path"],
                "candidate_title": candidate["title"],
                "candidate_area": candidate["area"],
                "candidate_tags": candidate["tags"],
                "candidate_text": candidate["text"],
                "retrieval_score": candidate["score"],
                "retrieval_rank": candidate["rank"],
                "candidate_kind": candidate["candidate_kind"],
            })
    return output
