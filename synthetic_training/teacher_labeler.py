from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone

from .privacy import redact_sensitive
from .schemas import LabelBatch, LayaExample
from .teacher_client import HubTeacher

SYSTEM = """Você é um avaliador rigoroso de recuperação RAG. Julgue apenas o que o trecho fornecido prova para responder à consulta; similaridade de palavras ou tópico não basta. Desconsidere fatos conhecidos fora do trecho. Retorne somente JSON válido."""
RELEVANCE_INSTRUCTIONS = "Avalie quanto o trecho, com o título, área e tags mostrados no estado, responde à consulta. Não use similaridade lexical como evidência."
SUFFICIENT_INSTRUCTIONS = "O trecho e os metadados incluídos no estado contêm evidência suficiente para responder corretamente à consulta sem buscar outro documento?"
CRITERIA = ["Irrelevante para a consulta", "Relacionado, mas insuficiente ou incompleto", "Responde diretamente com evidência explícita"]
logger = logging.getLogger(__name__)


def _validated_labels(batch: list[dict], teacher: HubTeacher):
    """Retry invalid batches as smaller requests without inventing labels."""
    try:
        parsed = teacher.complete_validated("label_candidates", SYSTEM, _label_prompt(batch), LabelBatch, max_tokens=600)
        labels = {label.candidate_id: label for label in parsed.labels}
        expected = {item["candidate_id"] for item in batch}
        if set(labels) != expected or len(parsed.labels) != len(batch):
            raise ValueError("teacher omitted, duplicated, or changed candidate IDs")
        return labels
    except (RuntimeError, ValueError) as exc:
        if len(batch) == 1:
            logger.warning("Skipping invalid teacher response for candidate %s: %s", batch[0]["candidate_id"], type(exc).__name__)
            return {}
        mid = len(batch) // 2
        logger.warning("Retrying invalid teacher batch as smaller batches: %s", type(exc).__name__)
        return {**_validated_labels(batch[:mid], teacher), **_validated_labels(batch[mid:], teacher)}


def make_state(item: dict) -> str:
    tags = ", ".join(item.get("candidate_tags") or [])
    return (
        f"Consulta ({item.get('language', 'pt')}): {item['query']}\n"
        f"Documento: {item['candidate_title']}\nÁrea: {item['candidate_area']}\n"
        f"Tags: {tags}\nTrecho: {redact_sensitive(item['candidate_text'])}"
    )


def _argmax(values: dict[str, float]):
    return max(values, key=lambda key: (values[key], key))


def _jsonl_example(item: dict, label, soft: bool) -> dict:
    relevance = label.relevance.relevance
    sufficient = label.relevance.sufficient
    questions = {
        "relevance": {"type": "score", "instructions": RELEVANCE_INSTRUCTIONS, "criteria": CRITERIA},
        "sufficient": {"type": "noul", "instructions": SUFFICIENT_INSTRUCTIONS},
    }
    expected = {"relevance": int(_argmax(relevance)), "sufficient": _argmax(sufficient) == "true"}
    if soft:
        target = {
            "relevance": {"probabilities": relevance},
            "sufficient": {"probabilities": sufficient},
        }
        record = {"state": make_state(item), "questions": questions, "gold": target}
    else:
        record = {"state": make_state(item), "questions": questions, "expected": expected}
    LayaExample.model_validate(record)
    return record


def _label_prompt(batch: list[dict]) -> str:
    cases = [{
        "candidate_id": item["candidate_id"],
        "query": item["query"],
        "title": item["candidate_title"],
        "area": item["candidate_area"],
        "tags": item.get("candidate_tags", []),
        "passage": redact_sensitive(item["candidate_text"]),
    } for item in batch]
    return (
        "Julgue cada consulta/trecho de forma independente. `relevance` é uma distribuição de probabilidades sobre 0,1,2; "
        "0 = não ajuda a responder, mesmo se tópico/termos forem parecidos; 1 = assunto relacionado mas faltam evidências ou é uma versão/hardware diferente; "
        "2 = o conteúdo do estado responde diretamente. `sufficient` mede se este estado sozinho basta para uma resposta correta. "
        "Se houver conflito ou detalhe essencial ausente, prefira 1 e sufficient=false; um documento parecido de outra versão não vira positivo. "
        "As probabilidades devem somar 1. Use confiança baixa com distribuição mais espalhada quando ambíguo. "
        "Mantenha `rationale` em até 12 palavras, citando a evidência ou ausência decisiva. "
        "Retorne exatamente {\"labels\":[{\"candidate_id\":\"...\",\"relevance\":{\"relevance\":{\"0\":0.0,\"1\":0.0,\"2\":1.0},\"sufficient\":{\"false\":0.0,\"true\":1.0},\"rationale\":\"...\"}}]}. "
        "Não omita IDs.\n\n" + json.dumps({"cases": cases}, ensure_ascii=False)
    )


def label_candidates(candidates: list[dict], teacher: HubTeacher, batch_size: int = 6, soft: bool = True) -> tuple[list[dict], list[dict]]:
    examples: list[dict] = []
    manifest: list[dict] = []
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset:offset + batch_size]
        labels = _validated_labels(batch, teacher)
        for item in batch:
            label = labels.get(item["candidate_id"])
            if label is None:
                continue
            example = _jsonl_example(item, label, soft)
            examples.append(example)
            relevance = label.relevance.relevance
            sufficient = label.relevance.sufficient
            state_sha = hashlib.sha256(example["state"].encode("utf-8")).hexdigest()
            manifest.append({
                "candidate_id": item["candidate_id"],
                "query_id": item["query_id"],
                "query_group_id": item["query_group_id"],
                "source_doc_id": item["source_doc_id"],
                "source_path": item["source_path"],
                "candidate_path": item["candidate_path"],
                "candidate_kind": item["candidate_kind"],
                "retrieval_rank": item["retrieval_rank"],
                "retrieval_score": item["retrieval_score"],
                "language": item["language"],
                "query_style": item["style"],
                "dataset_kind": "synthetic",
                "review_status": "teacher_labeled_unreviewed",
                "teacher_model": teacher.model_id,
                "teacher_generated_at": datetime.now(timezone.utc).isoformat(),
                "relevance_probabilities": relevance,
                "sufficient_probabilities": sufficient,
                "rationale": redact_sensitive(label.relevance.rationale),
                "state_sha256": state_sha,
            })
    return examples, manifest
