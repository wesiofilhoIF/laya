from __future__ import annotations

import hashlib
import json
import re
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import SETTINGS, TEACHER_CANDIDATES
from .document_loader import Document, load_documents
from .teacher_client import HubTeacher
from .teacher_labeler import label_candidates


def _chunks_with(doc: Document, pattern: str) -> list[str]:
    return [chunk for chunk in doc.chunks if re.search(pattern, chunk, re.IGNORECASE)]


def _fixture(docs: list[Document]) -> list[dict]:
    direct = None
    direct_doc = None
    for doc in docs:
        candidates = _chunks_with(doc, r"RTX\s*4070.{0,100}(?:12\s*GB|12\s*GiB)|(?:12\s*GB|12\s*GiB).{0,100}RTX\s*4070")
        if candidates:
            direct, direct_doc = candidates[0][:1100], doc
            break
    if direct is None:
        raise RuntimeError("no local technical document contains the fixture's RTX 4070/12 GB evidence")
    wrong = None
    wrong_doc = None
    for doc in docs:
        if doc.doc_id == direct_doc.doc_id:
            continue
        other = _chunks_with(doc, r"\b(?:RTX\s*(?:30\d\d|50\d\d|60\d\d)|V100|P100|RX\s*\d{4})\b")
        if other:
            wrong, wrong_doc = other[0][:1100], doc
            break
    if wrong is None:
        # A passage from another local document is still a useful unrelated-negative control.
        wrong_doc = next((doc for doc in docs if doc.doc_id != direct_doc.doc_id), None)
        if wrong_doc is None:
            raise RuntimeError("need at least two local technical documents for teacher comparison")
        wrong = wrong_doc.chunks[0][:1100]
    unrelated_doc = next((doc for doc in docs if doc.doc_id not in {direct_doc.doc_id, wrong_doc.doc_id} and not re.search(r"GPU|RTX|VRAM|CUDA|benchmark|quantiza", doc.body, re.IGNORECASE)), None)
    if unrelated_doc is None:
        unrelated_doc = next((doc for doc in docs if doc.doc_id not in {direct_doc.doc_id, wrong_doc.doc_id}), None)
    if unrelated_doc is None:
        unrelated_doc, unrelated = wrong_doc, wrong
    else:
        unrelated = unrelated_doc.chunks[0][:1100]

    query = f"Qual GPU e a capacidade de VRAM do benchmark descrito em '{direct_doc.title}'?"
    specs = [
        ("direct", direct_doc, direct),
        ("wrong_hardware", wrong_doc, wrong),
        ("unrelated", unrelated_doc, unrelated),
    ]
    cases = []
    for kind, doc, text in specs:
        candidate_id = hashlib.sha256(f"teacher-pilot\0{kind}\0{doc.doc_id}\0{text}".encode()).hexdigest()[:24]
        cases.append({
            "candidate_id": candidate_id,
            "query_id": "teacher-pilot-query",
            "query_group_id": "teacher-pilot-query",
            "source_doc_id": direct_doc.doc_id,
            "source_path": direct_doc.path,
            "source_title": direct_doc.title,
            "source_area": direct_doc.area,
            "source_tags": list(direct_doc.tags),
            "source_chunk": direct,
            "query": query,
            "language": "pt",
            "style": "direct",
            "target_claim": "hardware da GPU e memória VRAM",
            "kind": "teacher_pilot_control",
            "teacher_model": None,
            "candidate_path": doc.path,
            "candidate_title": doc.title,
            "candidate_area": doc.area,
            "candidate_tags": list(doc.tags),
            "candidate_text": text,
            "retrieval_rank": None,
            "retrieval_score": None,
            "candidate_kind": kind,
            "fixture_kind": kind,
        })
    return cases


def run(models: tuple[str, ...] = TEACHER_CANDIDATES) -> dict:
    docs = load_documents()
    cases = _fixture(docs)
    cache = __import__("synthetic_training.cache", fromlist=["TeacherCache"]).TeacherCache(SETTINGS.output_root / "teacher_cache.sqlite")
    available = HubTeacher(models[0]).available_models()
    target = SETTINGS.benchmark_root / "teacher-evaluation.json"
    results: list[dict] = []
    if target.exists():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous.get("protocol_id") == "local-evidence-controls-v2-no-reasoning":
                results = [item for item in previous.get("results", []) if item.get("model") not in models]
        except (OSError, json.JSONDecodeError):
            pass
    for model_id in models:
        if model_id not in available:
            results.append({"model": model_id, "ok": False, "error": "not present in Hub model catalog"})
            continue
        teacher = HubTeacher(model_id, cache, timeout_s=300)
        started = time.perf_counter()
        try:
            _, manifest = label_candidates(cases, teacher, batch_size=len(cases), soft=True)
            labels = {row["candidate_id"]: row for row in manifest}
            conditions = []
            for case in cases:
                row = labels[case["candidate_id"]]
                rel = row["relevance_probabilities"]
                suff = row["sufficient_probabilities"]
                rel_argmax = int(max(rel, key=lambda k: (rel[k], k)))
                suff_argmax = max(suff, key=lambda k: (suff[k], k)) == "true"
                kind = case["fixture_kind"]
                passed = (rel_argmax == 2 and suff_argmax) if kind == "direct" else ((rel_argmax in (0, 1) and not suff_argmax) if kind == "wrong_hardware" else (rel_argmax == 0 and not suff_argmax))
                conditions.append({"control": kind, "relevance_argmax": rel_argmax, "sufficient": suff_argmax, "passed": passed})
            results.append({
                "model": model_id,
                "ok": True,
                "quality_controls_passed": sum(c["passed"] for c in conditions),
                "quality_controls_total": len(conditions),
                "latency_s": round(teacher.last_latency_s, 3),
                "elapsed_s": round(time.perf_counter() - started, 3),
                "usage": teacher.last_usage,
                "controls": conditions,
            })
        except Exception as exc:
            results.append({"model": model_id, "ok": False, "elapsed_s": round(time.perf_counter() - started, 3), "error": f"{type(exc).__name__}: {str(exc)[:240]}"})
        # Persist a checkpoint after every model so interruptions do not erase
        # results already measured for earlier candidates.
        report = _make_report(docs, results)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _make_report(docs, results)


def _make_report(docs: list[Document], results: list[dict]) -> dict:
    successful = [item for item in results if item["ok"]]
    selected = max(successful, key=lambda item: (item["quality_controls_passed"], -item["latency_s"])) if successful else None
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol_id": "local-evidence-controls-v2-no-reasoning",
        "fixture_documents": len(docs),
        "fixture_kind": "local evidence controls; not a human-reviewed training set",
        "results": results,
        "selection": selected["model"] if selected else None,
        "selection_rule": "maximize evidence-control passes first, then minimize measured latency; inspect each control before adopting",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", help="Limit the pilot to one or more exact Hub model IDs; repeat to compare.")
    args = parser.parse_args()
    print(json.dumps(run(tuple(args.model) if args.model else TEACHER_CANDIDATES), ensure_ascii=False, indent=2))
