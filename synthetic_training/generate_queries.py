from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from collections.abc import Callable, Iterable

from .config import SETTINGS
from .document_loader import Document, generation_context
from .schemas import QueryBatch
from .teacher_client import HubTeacher

SYSTEM = """Você é um gerador de consultas de avaliação de recuperação documental. Use apenas fatos presentes nos trechos fornecidos. Não responda às perguntas e não invente nomes, versões, números ou configurações. Retorne somente JSON válido."""


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold(), flags=re.UNICODE).split())


def _id(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:24]


def generate_queries(
    documents: list[Document],
    teacher: HubTeacher,
    batch_size: int | None = None,
    max_per_doc: int = 3,
    *,
    existing_queries: list[dict] | None = None,
    completed_doc_ids: Iterable[str] = (),
    on_batch: Callable[[list[str], list[dict]], None] | None = None,
) -> list[dict]:
    result: list[dict] = list(existing_queries or [])
    seen_queries: set[str] = {_norm(item["query"]) for item in result if item.get("query")}
    completed = set(completed_doc_ids)
    pending = [doc for doc in documents if doc.doc_id not in completed]
    size = batch_size or SETTINGS.generation_batch_size
    for offset in range(0, len(pending), size):
        batch = pending[offset:offset + size]
        contexts = [generation_context(doc) for doc in batch]
        prompt = (
            "Para cada documento, gere até 3 perguntas distintas que um usuário realmente faria para localizar uma evidência desse trecho. "
            "Distribua português e inglês quando o conteúdo permitir; inclua linguagem técnica, informal e uma variação curta com abreviação ou erro leve quando natural. "
            "Não crie perguntas respondidas apenas pelo título ou por conhecimento geral. `target_claim` deve ser uma paráfrase curta de uma afirmação explícita no excerpt. "
            "Preserve exatamente cada doc_id. Retorne {\"documents\":[{\"doc_id\":\"...\",\"questions\":[{\"query\":\"...\",\"language\":\"pt|en|mixed\",\"style\":\"direct|informal|typo|technical\",\"target_claim\":\"...\"}]}]}.\n\n"
            + json.dumps({"documents": contexts}, ensure_ascii=False)
        )
        response = teacher.complete_validated("generate_queries", SYSTEM, prompt, QueryBatch, max_tokens=2200)
        expected = {d.doc_id: d for d in batch}
        batch_result: list[dict] = []
        for group in response.documents:
            doc = expected.get(group.doc_id)
            if not doc:
                continue
            for proposed in group.questions[:max_per_doc]:
                query_key = _norm(proposed.query)
                if not query_key or query_key in seen_queries:
                    continue
                seen_queries.add(query_key)
                query_id = _id(doc.doc_id, query_key)
                batch_result.append({
                    "query_id": query_id,
                    "query_group_id": _id(doc.doc_id, _norm(proposed.target_claim)),
                    "source_doc_id": doc.doc_id,
                    "source_path": doc.path,
                    "source_title": doc.title,
                    "source_area": doc.area,
                    "source_tags": list(doc.tags),
                    "source_created": doc.created,
                    "source_updated": doc.updated,
                    "source_chunk": generation_context(doc)["excerpt"],
                    "query": proposed.query,
                    "language": proposed.language,
                    "style": proposed.style,
                    "target_claim": proposed.target_claim,
                    "kind": "synthetic",
                    "teacher_model": teacher.model_id,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                })
        result.extend(batch_result)
        if on_batch:
            on_batch([doc.doc_id for doc in batch], batch_result)
    return result
