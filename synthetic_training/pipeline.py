from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .cache import TeacherCache
from .config import SETTINGS, TEACHER_CANDIDATES
from .document_loader import load_documents
from .generate_queries import generate_queries
from .mine_negatives import mine_candidates
from .split_dataset import split_compatible, split_for_document, write_splits
from .teacher_client import HubTeacher
from .teacher_labeler import label_candidates
from .validate_dataset import validate_file


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        tmp = Path(handle.name)
    tmp.replace(path)


def _atomic_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp = Path(handle.name)
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _update_state(**fields):
    path = SETTINGS.rag_root / "training_state.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"schema_version": 1}
    state.update(fields)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(path, state)


def _select_for_labeling(pool: list[dict], target: int, seed: int) -> list[dict]:
    pool = [row for row in pool if split_compatible(row, seed)]
    buckets = {name: [] for name in ("train", "validation", "test")}
    for row in pool:
        buckets[split_for_document(row["source_path"], seed)].append(row)
    rng = random.Random(seed)
    selected = []
    quotas = {"train": round(target * 0.70), "validation": round(target * 0.15)}
    quotas["test"] = target - quotas["train"] - quotas["validation"]
    for split_name, quota in quotas.items():
        values = buckets[split_name]
        rng.shuffle(values)
        # Label 1.8x the target to absorb teacher-label and dedupe variability.
        selected.extend(values[:max(quota * 2, quota + 25)])
    return selected


def run(target_pairs: int = 500, teacher_id: str | None = None, max_documents: int | None = None, resume: bool = True) -> dict:
    teacher_id = teacher_id or SETTINGS.primary_teacher
    if not teacher_id:
        raise ValueError(f"choose a teacher model from the live Hub catalog: {', '.join(TEACHER_CANDIDATES)}")
    cache = TeacherCache(SETTINGS.output_root / "teacher_cache.sqlite")
    teacher = HubTeacher(teacher_id, cache)
    available = teacher.available_models()
    if teacher_id not in available:
        raise ValueError(f"teacher model is absent from Hub /v1/models: {teacher_id}")

    teacher_slug = teacher_id.replace("/", "_").replace(":", "_")
    run_dir = SETTINGS.output_root / f"pilot-{teacher_slug}"
    docs = load_documents()
    if max_documents:
        docs = docs[:max_documents]
    if not docs:
        raise RuntimeError("no safe Markdown documents found under approved technical Vault areas")
    _update_state(phase="synthetic_generation", status="in_progress", teacher={"selected": teacher_id}, documents_loaded=len(docs), next_step="Generate query proposals, retrieve Qdrant candidates, and label batches with checkpoints.")

    query_path = run_dir / "queries.jsonl"
    queries = _read_jsonl(query_path) if resume else []
    if not queries:
        query_batches_path = run_dir / "query_batches.jsonl"
        query_batches = _read_jsonl(query_batches_path) if resume else []
        completed_doc_ids = {doc_id for batch in query_batches for doc_id in batch.get("processed_doc_ids", [])}
        recovered_queries = [query for batch in query_batches for query in batch.get("queries", [])]

        def persist_query_batch(processed_doc_ids: list[str], new_queries: list[dict]) -> None:
            query_batches.append({"processed_doc_ids": processed_doc_ids, "queries": new_queries})
            _atomic_jsonl(query_batches_path, query_batches)
            recovered_queries.extend(new_queries)
            completed_doc_ids.update(processed_doc_ids)
            _update_state(
                phase="synthetic_query_generation",
                teacher={"selected": teacher_id},
                query_documents_processed=len(completed_doc_ids),
                query_records=len(recovered_queries),
                next_step="Resume query generation from query_batches.jsonl, then mine Qdrant candidates.",
            )

        queries = generate_queries(
            docs,
            teacher,
            existing_queries=recovered_queries,
            completed_doc_ids=completed_doc_ids,
            on_batch=persist_query_batch,
        )
        _atomic_jsonl(query_path, queries)

    pool_path = run_dir / "candidate_pool.jsonl"
    pool = _read_jsonl(pool_path) if resume else []
    mined_query_ids = {row["query_id"] for row in pool}
    for offset in range(0, len(queries), 12):
        chunk = [q for q in queries[offset:offset + 12] if q["query_id"] not in mined_query_ids]
        if chunk:
            pool.extend(mine_candidates(chunk, docs))
            mined_query_ids.update(q["query_id"] for q in chunk)
            _atomic_jsonl(pool_path, pool)
            _update_state(candidate_pairs_mined=len(pool), query_records=len(queries), next_step="Continue candidate mining/teacher labeling from cached checkpoints.")

    selected = _select_for_labeling(pool, target_pairs, SETTINGS.seed)
    raw_manifest_path = run_dir / "manifest.jsonl"
    raw_gold_path = run_dir / "gold.jsonl"
    raw_expected_path = run_dir / "expected.jsonl"
    manifest = _read_jsonl(raw_manifest_path) if resume else []
    raw_gold = _read_jsonl(raw_gold_path) if resume else []
    raw_expected = _read_jsonl(raw_expected_path) if resume else []
    if not (len(manifest) == len(raw_gold) == len(raw_expected)):
        raise RuntimeError("label checkpoints have different lengths; preserve and reconcile before resuming")
    if len({row["candidate_id"] for row in manifest}) != len(manifest):
        raise RuntimeError("label manifest contains duplicate candidate IDs; preserve and reconcile before resuming")
    for row, gold_item, expected_item in zip(manifest, raw_gold, raw_expected):
        state = gold_item.get("state", "")
        if (not state or state != expected_item.get("state") or
                hashlib.sha256(state.encode("utf-8")).hexdigest() != row.get("state_sha256")):
            raise RuntimeError("label checkpoint alignment or state hash mismatch; preserve and reconcile before resuming")
    existing = {row["candidate_id"] for row in manifest}
    gold_by_id = {row["candidate_id"]: example for row, example in zip(manifest, raw_gold)}
    expected_by_id = {row["candidate_id"]: example for row, example in zip(manifest, raw_expected)}
    quotas = {"train": round(target_pairs * 0.70), "validation": round(target_pairs * 0.15)}
    quotas["test"] = target_pairs - quotas["train"] - quotas["validation"]
    counts = {name: sum(split_for_document(row["source_path"], SETTINGS.seed) == name for row in manifest)
              for name in quotas}
    # Keep a modest reserve for deduplication and invalid responses. Work on the
    # smallest held-out groups first so that shortage is visible early.
    goals = {name: quota + max(8, math.ceil(quota * 0.10)) for name, quota in quotas.items()}
    pending = [item for item in selected if item["candidate_id"] not in existing]
    pending.sort(key=lambda item: {"test": 0, "validation": 1, "train": 2}[
        split_for_document(item["source_path"], SETTINGS.seed)])
    for offset in range(0, len(pending), SETTINGS.label_batch_size):
        batch = [item for item in pending[offset:offset + SETTINGS.label_batch_size]
                 if counts[split_for_document(item["source_path"], SETTINGS.seed)] <
                 goals[split_for_document(item["source_path"], SETTINGS.seed)]]
        if not batch:
            continue
        gold, batch_manifest = label_candidates(batch, teacher, batch_size=SETTINGS.label_batch_size, soft=True)
        # Use identical candidate ordering from the labeler and its manifest; only valid responses are appended.
        # Derive the hard representation from the exact validated soft labels.
        # A second teacher call could return a different or incomplete batch.
        expected = []
        for row, example in zip(batch_manifest, gold):
            relevance = row["relevance_probabilities"]
            sufficient = row["sufficient_probabilities"]
            expected.append({
                "state": example["state"], "questions": example["questions"],
                "expected": {
                    "relevance": int(max(relevance, key=lambda k: (relevance[k], k))),
                    "sufficient": max(sufficient, key=lambda k: (sufficient[k], k)) == "true",
                },
            })
        for row, gold_item, expected_item in zip(batch_manifest, gold, expected):
            existing.add(row["candidate_id"])
            manifest.append(row)
            counts[split_for_document(row["source_path"], SETTINGS.seed)] += 1
            gold_by_id[row["candidate_id"]] = gold_item
            expected_by_id[row["candidate_id"]] = expected_item
        _atomic_jsonl(raw_manifest_path, manifest)
        _atomic_jsonl(raw_gold_path, [gold_by_id[row["candidate_id"]] for row in manifest if row["candidate_id"] in gold_by_id])
        _atomic_jsonl(raw_expected_path, [expected_by_id[row["candidate_id"]] for row in manifest if row["candidate_id"] in expected_by_id])
        _update_state(phase="teacher_labeling", teacher={"selected": teacher_id}, labeled_pairs=len(manifest), candidate_pairs_mined=len(pool), next_step="Finish labeling, group-safe sampling, validation, then official Laya dry-run.")

    # Restore a consistent id order when resuming from existing files.
    candidates_by_id = {row["candidate_id"]: row for row in selected}
    usable_ids = [row["candidate_id"] for row in manifest if row["candidate_id"] in candidates_by_id and row["candidate_id"] in gold_by_id and row["candidate_id"] in expected_by_id]
    random.Random(SETTINGS.seed).shuffle(usable_ids)
    quotas = {"train": round(target_pairs * 0.70), "validation": round(target_pairs * 0.15)}
    quotas["test"] = target_pairs - quotas["train"] - quotas["validation"]
    chosen: list[str] = []
    split_counts = {"train": 0, "validation": 0, "test": 0}
    for candidate_id in usable_ids:
        row = next((m for m in manifest if m["candidate_id"] == candidate_id), None)
        if not row or not split_compatible(candidates_by_id[candidate_id], SETTINGS.seed):
            continue
        split_name = split_for_document(row["source_path"], SETTINGS.seed)
        if split_counts[split_name] < quotas[split_name]:
            chosen.append(candidate_id)
            split_counts[split_name] += 1
    chosen_manifest = [next(m for m in manifest if m["candidate_id"] == key) for key in chosen]
    chosen_gold = [gold_by_id[key] for key in chosen]
    chosen_expected = [expected_by_id[key] for key in chosen]
    final_dir = run_dir / "final"
    _atomic_jsonl(final_dir / "gold_all.jsonl", chosen_gold)
    _atomic_jsonl(final_dir / "expected_all.jsonl", chosen_expected)
    _atomic_jsonl(final_dir / "manifest_all.jsonl", chosen_manifest)
    split_report = write_splits(chosen_gold, chosen_manifest, final_dir, SETTINGS.seed)
    reports = [validate_file(final_dir / f"{name}.{representation}.jsonl") for name in ("train", "validation", "test") for representation in ("gold", "expected") if (final_dir / f"{name}.{representation}.jsonl").exists()]
    complete = len(chosen) == target_pairs and sum(split_report["counts"].values()) == target_pairs and all(item["valid"] for item in reports)
    result = {
        "teacher_model": teacher_id,
        "documents": len(docs),
        "queries": len(queries),
        "candidate_pool": len(pool),
        "labeled": len(manifest),
        "pilot_pairs": len(chosen),
        "run_dir": str(run_dir),
        "target_pairs": target_pairs,
        "split": split_report,
        "validation": reports,
        "complete": complete,
    }
    _atomic_json(run_dir / "report.json", result)
    _update_state(
        phase="pilot_dataset_validation" if complete else "pilot_dataset_incomplete",
        status="in_progress" if complete else "needs_more_data",
        teacher={"selected": teacher_id},
        dataset={"target": target_pairs, "synthetic_pairs": sum(split_report["counts"].values()), "real_teacher_labeled": 0, "human_reviewed": 0, **split_report["counts"]},
        next_step="Run official laya-train --dry-run on train.gold.jsonl." if complete else "Inspect split coverage and mine more safe document/query groups; do not start training on an incomplete pilot.",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate, retrieve, label, validate and split local RAG synthetic pairs.")
    parser.add_argument("--target-pairs", type=int, default=500)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run(args.target_pairs, args.teacher, args.max_documents, not args.no_resume), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
