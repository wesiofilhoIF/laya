from __future__ import annotations

import json
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel

from .cache import TeacherCache
from .config import SETTINGS

T = TypeVar("T", bound=BaseModel)


def _json_object(text: str) -> dict:
    clean = text.strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.IGNORECASE)
    start, end = clean.find("{"), clean.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("teacher response did not contain a JSON object")
    value = json.loads(clean[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("teacher JSON must be an object")
    return value


class HubTeacher:
    def __init__(self, model_id: str, cache: TeacherCache | None = None, timeout_s: float | None = None):
        self.model_id = model_id
        self.cache = cache
        self.timeout_s = timeout_s or SETTINGS.teacher_timeout_s
        self.last_latency_s = 0.0
        self.last_usage: dict = {}

    def available_models(self) -> set[str]:
        response = httpx.get(f"{SETTINGS.hub_url.rstrip('/')}/v1/models", timeout=10)
        response.raise_for_status()
        return {item.get("id", "") for item in response.json().get("data", [])}

    def complete_validated(self, purpose: str, system: str, prompt: str, schema: type[T], max_tokens: int = 1200) -> T:
        cache_key = TeacherCache.key(self.model_id, purpose, system, prompt)
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return schema.model_validate(cached)

        last_error: Exception | None = None
        for attempt in range(SETTINGS.max_retries + 1):
            user_prompt = prompt
            if attempt:
                user_prompt += f"\n\nA resposta anterior falhou validação ({type(last_error).__name__}). Corrija o JSON, preserve IDs e não inclua texto fora do objeto."
            body = {
                "model": self.model_id,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}],
                "temperature": 0.1,
                "max_tokens": max_tokens,
                "stream": False,
                # The Hub proxies to several local backends; NInfer rejects
                # OpenAI's response_format parameter. Pydantic validation plus
                # a strict JSON prompt gives us a portable structured contract.
                # Disable long reasoning traces for this bounded extraction job.
                "reasoning_effort": "none",
            }
            started = time.perf_counter()
            try:
                response = httpx.post(f"{SETTINGS.hub_url.rstrip('/')}/v1/chat/completions", json=body, timeout=self.timeout_s)
                response.raise_for_status()
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                value = schema.model_validate(_json_object(content))
                self.last_latency_s = time.perf_counter() - started
                self.last_usage = result.get("usage") or {}
                parsed = value.model_dump(mode="json")
                if self.cache:
                    self.cache.put(cache_key, self.model_id, purpose, parsed)
                return value
            except (httpx.HTTPError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                self.last_latency_s = time.perf_counter() - started
                if attempt >= SETTINGS.max_retries:
                    raise RuntimeError(f"teacher {self.model_id} failed for {purpose}: {type(exc).__name__}") from exc
                time.sleep(min(1.5 * (attempt + 1), 4))
        raise RuntimeError(f"teacher {self.model_id} failed for {purpose}") from last_error
