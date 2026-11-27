"""Pool and locally label Qdrant/BGE candidates for exploratory real-query evaluation.

Some retrieved documents may have appeared during training: never report this as a
document-independent test or use it to tune a final threshold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx

from .cache import TeacherCache
from .config import SETTINGS
from .document_loader import load_documents
from .mine_negatives import _candidate_id
from .pipeline import _atomic_jsonl, _read_jsonl, _update_state
from .privacy import redact_sensitive
from .split_dataset import split_for_document
from .teacher_client import HubTeacher
from .teacher_labeler import label_candidates
from .train_laya import _gpu_sample, _hub_gpu_residents
from rag_core.adapters import LlamaCppEmbedder, QdrantVectorStore, BgeHttpReranker

OUT = SETTINGS.rag_root / 'datasets' / 'evaluation' / 'retrieval-exploratory-v1'
TEACHER = 'strata/inkling-2-mini-sq-10'


def pool():
    source = _read_jsonl(SETTINGS.rag_root / 'datasets/evaluation/real-inkling-v1/candidates.jsonl')
    queries = {}
    for item in source:
        queries.setdefault(item['query_id'], item)
    docs = {d.path: d for d in load_documents()}
    embed, store, reranker = LlamaCppEmbedder(SETTINGS.embedding_url), QdrantVectorStore(SETTINGS.qdrant_url, SETTINGS.qdrant_collection), BgeHttpReranker(SETTINGS.rerank_url)
    progress_path = OUT / 'pool_batches.jsonl'
    batches = _read_jsonl(progress_path)
    completed = {batch['query_id'] for batch in batches}
    records = [row for batch in batches for row in batch['candidates']]
    for query in list(queries.values())[:10]:
        if query['query_id'] in completed:
            continue
        first = len(records)
        vector = embed.embed(query['query'])
        if vector is None:
            raise RuntimeError('embedding service unavailable')
        hits = store.search(vector, filters=None, limit=30, score_threshold=0.0)
        filtered, seen = [], set()
        for rank, hit in enumerate(hits, 1):
            doc = docs.get(hit.get('path'))
            text = redact_sensitive(str(hit.get('text') or ''))[:1200]
            if not doc or not text:
                continue
            candidate_id = _candidate_id(query['query_id'], doc.path, text)
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            filtered.append({**hit, 'text': text, 'qdrant_rank': rank, 'candidate_id': candidate_id})
        ranked = reranker.rank(query['query'], filtered)
        if ranked is None or len(ranked) != len(filtered) or len({h['candidate_id'] for h in ranked}) != len(filtered):
            raise RuntimeError('BGE service unavailable or returned incomplete ranking')
        for rank, hit in enumerate(ranked, 1):
            hit['bge_rank'] = rank
        bge = {h['candidate_id']: h for h in ranked}
        selected_ids = {h['candidate_id'] for h in filtered[:10]} | {h['candidate_id'] for h in ranked[:10]}
        for hit in filtered:
            if hit['candidate_id'] not in selected_ids:
                continue
            doc = docs[hit['path']]
            bg = bge[hit['candidate_id']]
            records.append({'candidate_id': hit['candidate_id'], 'query_id': query['query_id'],
                'query_group_id': query['query_id'], 'query': query['query'], 'language': 'und', 'style': 'real',
                'source_doc_id': doc.doc_id, 'source_path': doc.path, 'candidate_path': doc.path,
                'candidate_title': doc.title, 'candidate_area': doc.area, 'candidate_tags': list(doc.tags),
                'candidate_text': hit['text'], 'candidate_kind': 'qdrant_exploratory',
                'retrieval_rank': hit['qdrant_rank'], 'retrieval_score': hit['score'],
                'bge_rank': bg['bge_rank'], 'bge_score': bg['rerank_score'],
                'document_split': split_for_document(doc.path), 'corpus_leakage_possible': True})
        batches.append({'query_id': query['query_id'], 'candidates': records[first:]})
        _atomic_jsonl(progress_path, batches)
    return records


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = _read_jsonl(OUT / 'candidates.jsonl')
    if not candidates:
        candidates = pool()
        _atomic_jsonl(OUT / 'candidates.jsonl', candidates)
    manifest, gold, expected = (_read_jsonl(OUT / name) for name in ('manifest.jsonl', 'gold.jsonl', 'expected.jsonl'))
    if not len(manifest) == len(gold) == len(expected):
        raise RuntimeError('exploratory checkpoints have different lengths')
    for row, g, e in zip(manifest, gold, expected):
        if g.get('state') != e.get('state') or hashlib.sha256(g.get('state', '').encode()).hexdigest() != row.get('state_sha256'):
            raise RuntimeError('exploratory checkpoint hash mismatch')
    done = {x['candidate_id'] for x in manifest}
    pending = [x for x in candidates if x['candidate_id'] not in done]
    if pending:
        gpu = _gpu_sample()
        queue = httpx.get('http://127.0.0.1:8188/queue', timeout=5)
        queue.raise_for_status()
        queue = queue.json()
        if not isinstance(queue, dict) or not {'queue_running', 'queue_pending'} <= queue.keys():
            raise RuntimeError('cannot verify ComfyUI queue')
        active = _hub_gpu_residents()
        ids = set()
        def collect(v):
            if isinstance(v, str): ids.add(v)
            elif isinstance(v, dict):
                for x in v.values(): collect(x)
            elif isinstance(v, (tuple, list)):
                for x in v: collect(x)
        collect(active)
        if (not gpu or ids - {TEACHER} or (TEACHER not in ids and gpu['vram_total_mib'] - gpu['vram_used_mib'] < 9500)
                or queue['queue_running'] or queue['queue_pending']):
            raise RuntimeError('GPU or ComfyUI busy; refusing teacher load')
        teacher = HubTeacher(TEACHER, TeacherCache(SETTINGS.output_root / 'teacher_cache.sqlite'))
        for i in range(0, len(pending), SETTINGS.label_batch_size):
            batch = pending[i:i + SETTINGS.label_batch_size]
            examples, labeled = label_candidates(batch, teacher, batch_size=SETTINGS.label_batch_size, soft=True)
            candidates_by_id = {x['candidate_id']: x for x in batch}
            for row, example in zip(labeled, examples):
                candidate = candidates_by_id[row['candidate_id']]
                row.update(dataset_kind='real_retrieval_exploratory', bge_rank=candidate['bge_rank'],
                           bge_score=candidate['bge_score'], document_split=candidate['document_split'],
                           corpus_leakage_possible=True)
                rel, suff = row['relevance_probabilities'], row['sufficient_probabilities']
                expected.append({'state': example['state'], 'questions': example['questions'],
                    'expected': {'relevance': int(max(rel, key=lambda k: (rel[k], k))),
                                 'sufficient': max(suff, key=lambda k: (suff[k], k)) == 'true'}})
                manifest.append(row)
                gold.append(example)
            _atomic_jsonl(OUT / 'gold.jsonl', gold)
            _atomic_jsonl(OUT / 'expected.jsonl', expected)
            _atomic_jsonl(OUT / 'manifest.jsonl', manifest)
            _update_state(phase='exploratory_retrieval_labeling', status='in_progress',
                          exploratory_retrieval_labels=len(manifest),
                          next_step='Complete local pooled labels, unload teacher, evaluate ranking with explicit corpus overlap caveat.')
    return {'candidates': len(candidates), 'labeled': len(manifest), 'queries': len({x['query_id'] for x in candidates}),
            'complete': len(candidates) == len(manifest), 'corpus_leakage_possible': True, 'path': str(OUT)}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
