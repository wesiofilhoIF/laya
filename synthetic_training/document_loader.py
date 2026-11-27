from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .config import PRIORITY_TERMS, SETTINGS
from .privacy import redact_sensitive

ROOT = SETTINGS.rag_root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import indexer  # reuse the RAG's file safety rules and chunking contract
import vault_writer
from rag_core.frontmatter import parse_frontmatter


TRAINING_AREAS = {
    "Projects", "Projetos", "Homelab", "Benchmarks", "Agentes", "Infra",
    "Infraestrutura", "Infra Notebook", "Configs", "Proxmox", "Proxy Wesioiot",
}
SENSITIVE_PATH_PARTS = {".obsidian", ".git", "data", "secrets", "credentials", "financeiro", "saude"}
_HEADING = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    doc_id: str
    path: str
    title: str
    area: str
    tags: tuple[str, ...]
    created: str
    updated: str
    body: str
    chunks: tuple[str, ...]


def _frontmatter_parts(markdown: str) -> tuple[dict, str]:
    if not markdown.startswith("---"):
        return {}, markdown.strip()
    end = markdown.find("---", 3)
    if end < 0:
        return {}, markdown.strip()
    return parse_frontmatter(markdown), markdown[end + 3:].strip()


def _tags(value) -> tuple[str, ...]:
    if isinstance(value, str):
        values = re.split(r"[,#]", value)
    elif isinstance(value, list):
        values = value
    else:
        return ()
    return tuple(dict.fromkeys(str(v).strip().lstrip("#") for v in values if str(v).strip()))


def _clean_value(value) -> str:
    return redact_sensitive(str(value or "")).strip()[:240]


def _priority(doc: Document) -> int:
    searchable = f"{doc.path} {doc.title} {doc.body[:1600]}".casefold()
    return sum(term in searchable for term in PRIORITY_TERMS)


def _choose_chunk(doc: Document) -> str:
    if not doc.chunks:
        return ""
    return max(doc.chunks, key=lambda c: (sum(t in c.casefold() for t in PRIORITY_TERMS), min(len(c), 1000)))


def load_documents(vault_root: Path | None = None, areas: set[str] | None = None, max_file_bytes: int = 2_000_000) -> list[Document]:
    vault = (vault_root or SETTINGS.vault_root).expanduser().resolve()
    allowed = (areas or TRAINING_AREAS) & TRAINING_AREAS & set(vault_writer.ALLOW_AREAS)
    docs: list[Document] = []
    for area in sorted(allowed):
        directory = vault / area
        if not directory.is_dir():
            continue
        for path in directory.rglob("*.md"):
            try:
                relative = path.resolve().relative_to(vault).as_posix()
                if not indexer._is_safe_file(vault, path) or any(part.casefold() in SENSITIVE_PATH_PARTS for part in Path(relative).parts):
                    continue
                if path.stat().st_size > max_file_bytes:
                    continue
                raw = path.read_text(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue
            metadata, body = _frontmatter_parts(raw)
            body = redact_sensitive(body)
            title_match = _HEADING.search(body)
            title = _clean_value(metadata.get("title") or (title_match.group(1) if title_match else path.stem))
            if not body or not title:
                continue
            chunks = tuple(indexer._chunk_text(body, max_chars=1000, overlap=200))
            if not chunks:
                continue
            doc_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]
            docs.append(Document(
                doc_id=doc_id,
                path=relative,
                title=title,
                area=area,
                tags=_tags(metadata.get("tags")),
                created=_clean_value(metadata.get("created") or metadata.get("date")),
                updated=_clean_value(metadata.get("updated") or metadata.get("modified")),
                body=body,
                chunks=chunks,
            ))
    return sorted(docs, key=lambda d: (-_priority(d), d.path.casefold()))


def generation_context(doc: Document) -> dict:
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "area": doc.area,
        "tags": list(doc.tags),
        "created": doc.created,
        "updated": doc.updated,
        "excerpt": _choose_chunk(doc)[:1000],
    }
