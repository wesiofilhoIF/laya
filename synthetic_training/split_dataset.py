from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from .config import SETTINGS


def split_for_document(path: str, seed: int = SETTINGS.seed) -> str:
    digest = hashlib.sha256(f"{seed}\0{path}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if fraction < 0.70 else "validation" if fraction < 0.85 else "test"


def split_compatible(item: dict, seed: int = SETTINGS.seed) -> bool:
    return split_for_document(item["source_path"], seed) == split_for_document(item["candidate_path"], seed)


def _fingerprint(example: dict) -> str:
    normalized = re.sub(r"\W+", " ", example["state"].casefold(), flags=re.UNICODE).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def write_splits(examples: list[dict], manifest: list[dict], output_dir: Path, seed: int = SETTINGS.seed) -> dict:
    by_id = {row["candidate_id"]: row for row in manifest}
    groups: dict[str, list[tuple[dict, dict]]] = {"train": [], "validation": [], "test": []}
    seen_fingerprints: set[str] = set()
    dropped = {"missing_manifest": 0, "cross_split_document": 0, "duplicate_state": 0}
    pairs = [(example, by_id.get(row_id, {})) for row_id, example in (
        (m.get("candidate_id"), e) for m, e in zip(manifest, examples)
    )]
    random.Random(seed).shuffle(pairs)
    for example, row in pairs:
        if not row:
            dropped["missing_manifest"] += 1
            continue
        if split_for_document(row["source_path"], seed) != split_for_document(row["candidate_path"], seed):
            dropped["cross_split_document"] += 1
            continue
        fingerprint = _fingerprint(example)
        if fingerprint in seen_fingerprints:
            dropped["duplicate_state"] += 1
            continue
        seen_fingerprints.add(fingerprint)
        split_name = split_for_document(row["source_path"], seed)
        groups[split_name].append((example, row))

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, values in groups.items():
        with (output_dir / f"{split_name}.gold.jsonl").open("w", encoding="utf-8") as handle:
            for example, _ in values:
                handle.write(json.dumps(example, ensure_ascii=False) + "\n")
        with (output_dir / f"{split_name}.expected.jsonl").open("w", encoding="utf-8") as handle:
            for example, row in values:
                rel = row["relevance_probabilities"]
                suff = row["sufficient_probabilities"]
                expected = {
                    "state": example["state"],
                    "questions": example["questions"],
                    "expected": {
                        "relevance": int(max(rel, key=lambda k: (rel[k], k))),
                        "sufficient": max(suff, key=lambda k: (suff[k], k)) == "true",
                    },
                }
                handle.write(json.dumps(expected, ensure_ascii=False) + "\n")
        with (output_dir / f"{split_name}.manifest.jsonl").open("w", encoding="utf-8") as handle:
            for example, row in values:
                handle.write(json.dumps({**row, "split": split_name, "state_sha256": hashlib.sha256(example["state"].encode()).hexdigest()}, ensure_ascii=False) + "\n")

    return {"counts": {key: len(value) for key, value in groups.items()}, "dropped": dropped}
