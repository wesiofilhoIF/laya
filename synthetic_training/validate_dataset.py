from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from .privacy import has_secret_pattern
from .schemas import LayaExample


def _load_line(raw: str):
    def no_duplicate_keys(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out
    return json.loads(raw, object_pairs_hook=no_duplicate_keys)


def validate_file(path: Path) -> dict:
    counts = Counter()
    seen_states = set()
    errors = []
    total = 0
    for line_num, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        total += 1
        try:
            record = _load_line(raw)
            parsed = LayaExample.model_validate(record)
            if has_secret_pattern(parsed.state):
                raise ValueError("possible credential pattern found in state")
            if parsed.state in seen_states:
                counts["duplicate_state"] += 1
            seen_states.add(parsed.state)
            if parsed.expected is not None:
                counts[f"relevance_{parsed.expected['relevance']}"] += 1
                counts[f"sufficient_{str(parsed.expected['sufficient']).lower()}"] += 1
            else:
                rel = parsed.gold["relevance"]["probabilities"]
                counts[f"relevance_argmax_{max(rel, key=lambda k: (rel[k], k))}"] += 1
                suff = parsed.gold["sufficient"]["probabilities"]
                counts[f"sufficient_argmax_{max(suff, key=lambda k: (suff[k], k))}"] += 1
        except (json.JSONDecodeError, ValueError, ValidationError, TypeError, KeyError) as exc:
            errors.append({"line": line_num, "error": str(exc)[:300]})
            if len(errors) >= 25:
                break
    report = {"path": str(path), "examples": total, "counts": dict(counts), "errors": errors, "valid": not errors and total > 0}
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    reports = [validate_file(path) for path in args.files]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return 0 if all(r["valid"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
