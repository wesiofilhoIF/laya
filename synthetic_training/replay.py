"""Prepare a bounded replay mixture without training or automatic promotion."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
from pathlib import Path


def read_pairs(data, manifest):
    rows = [json.loads(x) for x in data.read_text().splitlines() if x.strip()]
    meta = [json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
    if len(rows) != len(meta):
        raise ValueError('data and manifest lengths differ')
    for row, entry in zip(rows, meta):
        if hashlib.sha256(row['state'].encode()).hexdigest() != entry['state_sha256']:
            raise ValueError('data and manifest hashes differ')
    return list(zip(rows, meta))


def query_key(row):
    first = row['state'].split('\n', 1)[0]
    value = first.split(':', 1)[-1]
    return ' '.join(re.sub(r'[^\w]+', ' ', value.casefold()).split())


def similar(a, b):
    return abs(len(a) - len(b)) <= max(len(a), len(b)) * .1 and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= .9


def mix(new, old, heldout, count, seed=42):
    blocked_docs = {m[k] for _, m in heldout for k in ('source_path', 'candidate_path')}
    blocked_queries = {m.get('query_id') for _, m in heldout} | {m.get('query_group_id') for _, m in heldout}
    heldout_queries = [query_key(r) for r, _ in heldout]
    chosen, seen = [], set()
    for row, meta in new:
        if any(meta[k] in blocked_docs for k in ('source_path', 'candidate_path')) or meta.get('query_id') in blocked_queries or meta.get('query_group_id') in blocked_queries or any(similar(query_key(row), q) for q in heldout_queries):
            raise ValueError('new training data overlaps held-out groups')
        state_hash = meta['state_sha256']
        if state_hash in seen:
            raise ValueError('new training data contains duplicate states')
        seen.add(state_hash)
        chosen.append((row, {**meta, 'replay': False}))
    eligible = []
    for row, meta in old:
        if any(meta[k] in blocked_docs for k in ('source_path', 'candidate_path')) or meta.get('query_id') in blocked_queries or meta.get('query_group_id') in blocked_queries:
            continue
        if any(similar(query_key(row), q) for q in heldout_queries) or meta['state_sha256'] in seen:
            continue
        eligible.append((row, meta))
    random.Random(seed).shuffle(eligible)
    replayed = 0
    for row, meta in eligible:
        if replayed >= count:
            break
        if meta['state_sha256'] in seen:
            continue
        seen.add(meta['state_sha256'])
        chosen.append((row, {**meta, 'replay': True}))
        replayed += 1
    return chosen, {'new': len(new), 'replayed': replayed, 'requested_replay': count, 'seed': seed}


def main():
    p = argparse.ArgumentParser()
    for name in ('new-data', 'new-manifest', 'old-data', 'old-manifest', 'out-data', 'out-manifest'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--heldout', nargs=2, type=Path, action='append', required=True, metavar=('DATA', 'MANIFEST'))
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.count < 0:
        p.error('--count must be nonnegative')
    heldout = [pair for data, manifest in a.heldout for pair in read_pairs(data, manifest)]
    pairs, report = mix(read_pairs(a.new_data, a.new_manifest), read_pairs(a.old_data, a.old_manifest), heldout, a.count, a.seed)
    if a.out_data.resolve() == a.out_manifest.resolve():
        raise ValueError('data and manifest output paths must differ')
    for path in (a.out_data, a.out_manifest):
        if path.exists():
            raise FileExistsError(f'refusing to overwrite {path}')
    for path, index in ((a.out_data, 0), (a.out_manifest, 1)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as handle:
            for pair in pairs:
                handle.write(json.dumps(pair[index], ensure_ascii=False) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
