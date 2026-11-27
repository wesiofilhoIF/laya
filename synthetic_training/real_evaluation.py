"""Construct a private, teacher-labeled real-query evaluation from the collector."""
from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import httpx

from .cache import TeacherCache
from .config import SETTINGS
from .document_loader import load_documents
from .pipeline import _atomic_jsonl, _read_jsonl, _update_state
from .privacy import has_secret_pattern, redact_sensitive
from .split_dataset import split_for_document
from .teacher_client import HubTeacher
from .teacher_labeler import label_candidates
from .train_laya import _gpu_sample, _hub_gpu_residents


def norm(text):
    return ' '.join(re.sub(r'[^\w]+', ' ', text.casefold()).split())


def digest(*parts):
    return hashlib.sha256('\0'.join(map(str, parts)).encode()).hexdigest()[:24]


def prepare_candidates():
    docs = {d.path: d for d in load_documents() if split_for_document(d.path) == 'test'}
    synthetic = SETTINGS.output_root / 'pilot-strata_inkling-2-mini-sq-10' / 'queries.jsonl'
    seen_synthetic = [norm(r['query']) for r in _read_jsonl(synthetic) if split_for_document(r['source_path']) != 'test']
    db = SETTINGS.rag_root / 'data' / 'rag_usage.db'
    with sqlite3.connect(f'file:{db}?mode=ro', uri=True) as con:
        rows = con.execute('''SELECT q.id, q.timestamp, q.query, c.chunk_index, c.chunk_text, c.source,
                                     c.cosine_score, c.rerank_score
                              FROM rag_queries q JOIN rag_chunks c ON c.query_id=q.id
                              WHERE length(trim(q.query)) BETWEEN 8 AND 320
                                AND length(trim(c.chunk_text)) > 30 AND c.was_relevant IS NULL
                              ORDER BY q.timestamp, c.chunk_index''').fetchall()
    groups = defaultdict(list)
    for qid, timestamp, query, index, text, path, cosine, rerank in rows:
        doc = docs.get(path)
        query, text = redact_sensitive(query), redact_sensitive(text[:1200])
        if not doc or has_secret_pattern(query) or has_secret_pattern(text):
            continue
        key = norm(query)
        if any(abs(len(key)-len(s)) <= max(len(key), len(s)) * .1 and
               difflib.SequenceMatcher(None, key, s, autojunk=False).ratio() >= .9 for s in seen_synthetic):
            continue
        query_id = digest('real-query', key)
        candidate_id = digest(query_id, path, text)
        groups[query_id].append({'query_id': query_id, 'query_group_id': query_id, 'candidate_id': candidate_id,
            'query': query, 'language': 'und', 'style': 'real', 'source_doc_id': doc.doc_id,
            'source_path': path, 'candidate_path': path, 'candidate_title': doc.title, 'candidate_area': doc.area,
            'candidate_tags': list(doc.tags), 'candidate_text': text, 'candidate_kind': 'real_collector_result',
            'retrieval_rank': index, 'retrieval_score': cosine, 'original_rerank_score': rerank,
            'collector_query_id_hash': digest('collector', qid), 'collector_timestamp': timestamp})
    candidates = []
    keys = [k for k, values in groups.items() if len({v['candidate_id'] for v in values}) >= 3]
    random.Random(42).shuffle(keys)
    for key in keys[:30]:
        unique = {v['candidate_id']: v for v in groups[key]}
        candidates.extend(list(unique.values())[:3])
    if len(candidates) < 90:
        raise RuntimeError(f'insufficient isolated real query groups: {len(candidates) // 3}')
    return candidates


def run():
    teacher_id = 'strata/inkling-2-mini-sq-10'
    path = SETTINGS.rag_root / 'datasets' / 'evaluation' / 'real-inkling-v1'
    path.mkdir(parents=True, exist_ok=True)
    candidates = _read_jsonl(path / 'candidates.jsonl')
    if not candidates:
        candidates = prepare_candidates()
        _atomic_jsonl(path / 'candidates.jsonl', candidates)
    manifest = _read_jsonl(path / 'manifest.jsonl')
    gold = _read_jsonl(path / 'gold.jsonl')
    expected = _read_jsonl(path / 'expected.jsonl')
    if not (len(manifest) == len(gold) == len(expected)):
        raise RuntimeError('real evaluation checkpoints disagree; preserve for reconciliation')
    for row, g, e in zip(manifest, gold, expected):
        if (g.get('state') != e.get('state') or
                hashlib.sha256(g.get('state', '').encode()).hexdigest() != row.get('state_sha256')):
            raise RuntimeError('real evaluation checkpoint hash mismatch; preserve for reconciliation')
    done = {r['candidate_id'] for r in manifest}
    pending = [r for r in candidates if r['candidate_id'] not in done]
    if pending:
        residents = _hub_gpu_residents()
        gpu = _gpu_sample()
        queue_response = httpx.get('http://127.0.0.1:8188/queue', timeout=5)
        queue_response.raise_for_status()
        queue = queue_response.json()
        if not isinstance(queue, dict) or not {'queue_running', 'queue_pending'} <= queue.keys():
            raise RuntimeError('cannot verify ComfyUI queue')
        ids = set()
        def collect(value):
            if isinstance(value, str):
                ids.add(value)
            elif isinstance(value, dict):
                for nested in value.values():
                    collect(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    collect(nested)
        collect(residents)
        free_enough = gpu and gpu['vram_total_mib'] - gpu['vram_used_mib'] >= 9500
        if (not gpu or ids - {teacher_id} or (teacher_id not in ids and not free_enough)
                or queue.get('queue_running') or queue.get('queue_pending')):
            raise RuntimeError('GPU or ComfyUI is busy; refusing to load the teacher')
        teacher = HubTeacher(teacher_id, TeacherCache(SETTINGS.output_root / 'teacher_cache.sqlite'))
        for offset in range(0, len(pending), SETTINGS.label_batch_size):
            batch = pending[offset:offset+SETTINGS.label_batch_size]
            examples, labeled = label_candidates(batch, teacher, batch_size=SETTINGS.label_batch_size, soft=True)
            by_id = {x['candidate_id']: x for x in batch}
            for row, example in zip(labeled, examples):
                candidate = by_id[row['candidate_id']]
                row.update(dataset_kind='real_teacher_labeled', collector_timestamp=candidate['collector_timestamp'],
                           collector_query_id_hash=candidate['collector_query_id_hash'],
                           original_rerank_score=candidate['original_rerank_score'])
                rel, suff = row['relevance_probabilities'], row['sufficient_probabilities']
                expected.append({'state': example['state'], 'questions': example['questions'],
                                 'expected': {'relevance': int(max(rel, key=lambda k: (rel[k], k))),
                                              'sufficient': max(suff, key=lambda k: (suff[k], k)) == 'true'}})
                manifest.append(row)
                gold.append(example)
            _atomic_jsonl(path / 'gold.jsonl', gold)
            _atomic_jsonl(path / 'expected.jsonl', expected)
            _atomic_jsonl(path / 'manifest.jsonl', manifest)
            _update_state(phase='real_evaluation_labeling', status='in_progress', real_evaluation_labeled=len(manifest),
                          next_step='Finish teacher labeling of real-query evaluation and compare models without tuning on it.')
    return {'pairs': len(manifest), 'queries': len({r['query_id'] for r in manifest}), 'teacher': teacher_id,
            'human_reviewed': False, 'path': str(path)}


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
