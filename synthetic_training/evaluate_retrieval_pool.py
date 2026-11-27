"""Compare ranking against pooled, teacher-labeled candidates; not corpus-wide recall."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(manifest, base_file, pilot_file):
    rows = load(manifest)
    predictions = {name: {x['candidate_id']: x for x in load(path)}
                   for name, path in [('base', base_file), ('pilot', pilot_file)]}
    groups = defaultdict(list)
    for row in rows:
        cid = row['candidate_id']
        if any(cid not in p for p in predictions.values()):
            raise ValueError('missing candidate prediction')
        if predictions['base'][cid]['expected'] != predictions['pilot'][cid]['expected']:
            raise ValueError('model prediction labels differ')
        groups[row['query_id']].append(row)
    result = {}
    for method in ('qdrant', 'qdrant_bge', 'qdrant_laya_base', 'qdrant_laya_pilot', 'qdrant_bge_laya_pilot'):
        p5, r5, r10, rr, ndcg = [], [], [], [], []
        for pool in groups.values():
            qdrant = sorted(pool, key=lambda r: (r['retrieval_rank'], r['candidate_id']))[:10]
            bge = sorted(pool, key=lambda r: (r['bge_rank'], r['candidate_id']))[:10]
            ranked = bge if method.startswith('qdrant_bge') else qdrant
            if 'laya' in method:
                model = 'base' if method.endswith('_base') else 'pilot'
                ranked = sorted(ranked, key=lambda r: (-predictions[model][r['candidate_id']]['relevance_probabilities']['2'], r['candidate_id']))
            relevance = lambda r: predictions['pilot'][r['candidate_id']]['expected']['relevance']
            relevant = sum(relevance(row) == 2 for row in pool)
            p5.append(sum(relevance(row) == 2 for row in ranked[:5]) / 5)
            if relevant:
                r5.append(sum(relevance(row) == 2 for row in ranked[:5]) / relevant)
                r10.append(sum(relevance(row) == 2 for row in ranked[:10]) / relevant)
                rr.append(next((1 / i for i, row in enumerate(ranked, 1) if relevance(row) == 2), 0))
            gain = lambda r: 2 ** relevance(r) - 1
            ideal = sorted((gain(row) for row in pool), reverse=True)[:10]
            idcg = sum(x / math.log2(i + 2) for i, x in enumerate(ideal))
            if idcg:
                dcg = sum(gain(row) / math.log2(i + 2) for i, row in enumerate(ranked[:10]))
                ndcg.append(dcg / idcg)
        mean = lambda a: sum(a) / len(a) if a else None
        result[method] = {'precision_at_5': mean(p5), 'pooled_recall_at_5': mean(r5),
                          'pooled_recall_at_10': mean(r10), 'mrr': mean(rr), 'ndcg_at_10': mean(ndcg),
                          'queries_with_direct_positive': len(rr), 'ndcg_queries': len(ndcg)}
    return {'queries': len(groups), 'labeled_candidates': len(rows), 'label_source': 'teacher_unreviewed',
            'document_split_counts': dict(Counter(x['document_split'] for x in rows)),
            'limitations': 'Exploratory full-corpus retrieval: some documents were in training. Recall is relative to the judged union of Qdrant/BGE top-10, not all relevant corpus chunks. BGE reranks retrieved technical documents among Qdrant top-30.',
            'metrics': result}


def main():
    p = argparse.ArgumentParser()
    for name in ('manifest', 'base', 'pilot', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    report = evaluate(a.manifest, a.base, a.pilot)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
