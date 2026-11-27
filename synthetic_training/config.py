from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    vault_root: Path = Field(default_factory=lambda: Path(os.environ.get("KNOWLEDGE_VAULT", "/home/paulo/Documentos/Obsidian Vault")))
    rag_root: Path = ROOT
    output_root: Path = ROOT / "datasets" / "synthetic"
    benchmark_root: Path = ROOT / "benchmarks"
    hub_url: str = os.environ.get("LAYA_HUB_URL", "http://127.0.0.1:20120")
    qdrant_url: str = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333")
    embedding_url: str = os.environ.get("EMBEDDING_URL", "http://127.0.0.1:8165")
    rerank_url: str = os.environ.get("RERANK_URL", "http://127.0.0.1:8166")
    qdrant_collection: str = os.environ.get("QDRANT_COLLECTION", "knowledge_vault")
    primary_teacher: str = os.environ.get("LAYA_TEACHER", "")
    review_teacher: str = os.environ.get("LAYA_REVIEW_TEACHER", "")
    max_retries: int = 2
    teacher_timeout_s: float = 180.0
    generation_batch_size: int = 3
    # Inkling's JSON response for six cases approached the 1k-token output cap
    # and the Hub returned 502 on the next batch. Three cases leave headroom.
    label_batch_size: int = 3
    max_candidates_per_query: int = 6
    retrieve_limit: int = 30
    target_pairs: int = 500
    seed: int = 42


SETTINGS = Settings()


TEACHER_CANDIDATES = (
    "strata/qwen3.8-flash-next-gyro-s",
    "ninfer/ornith-1.5-35b-a3b-mtp",
    "strata/inkling-2-mini-sq-10",
)

PRIORITY_TERMS = (
    "strata", "hotrod", "polystrata", "ninfer", "tandem", "llama.cpp", "koboldcpp",
    "vllm", "comfyui", "cuda", "quantiza", "kv cache", "benchmark", "hardware",
    "hermes", "oh my pi", "opencode", "mcp", "cachyos", "linux", "infraestrutura",
)
