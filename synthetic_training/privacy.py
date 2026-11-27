from __future__ import annotations

import re


_REDACTIONS = (
    (re.compile(r"(?i)\b(authorization|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|secret|password|passwd)\b\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"), r"\1=[REDACTED]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{16,}|AKIA[A-Z0-9]{16})\b"), "[REDACTED_CREDENTIAL]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{16,}"), "Bearer [REDACTED]"),
)


def redact_sensitive(text: str) -> str:
    result = text
    for pattern, replacement in _REDACTIONS:
        result = pattern.sub(replacement, result)
    return result


def has_secret_pattern(text: str) -> bool:
    check = re.sub(
        r"(?i)\b(?:authorization|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|secret|password|passwd)\b\s*[:=]\s*\[REDACTED\]",
        " ",
        text,
    )
    check = re.sub(r"\[REDACTED(?:_CREDENTIAL)?\]", " ", check, flags=re.IGNORECASE)
    return any(pattern.search(check) is not None for pattern, _ in _REDACTIONS)
