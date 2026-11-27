"""Ranking on the labeled collector subset, not an end-to-end retrieval benchmark."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def run(manifest, base, pilot):
    rows = load(manifest)
    predictions = {name: {x['candidate_id']: x for x in load(path)} for name, path in [('base', base), ('pilot', pilot)]}
    groups = defaultdict(list)
    for row in rows:
        cid = row['candidate_id']
        if any(cid not in p for p in predictions.values()):
            raise ValueError('missing predictions for a candidate')
        if predictions['base'][cid]['expected'] != predictions['pilot'][cid]['expected']:
            raise ValueError('labels differ between model prediction files')
        groups[row['query_id']].append(row)
    results = {}
    for method in ('cosine', 'bge_recorded', 'laya_base', 'laya_pilot', 'bge_then_laya_pilot'):
        reciprocal, p1, r1, ndcg = [], [], [], []
        for items in groups.values():
            def target(row):
                return predictions['pilot'][row['candidate_id']]['expected']['relevance']
            def key(row):
                if method == 'cosine': return float(row['retrieval_score'])
                if method == 'bge_recorded': return float(row['original_rerank_score'])
                source = predictions['base' if method == 'laya_base' else 'pilot'][row['candidate_id']]
                return float(source['relevance_probabilities']['2'])
            ranked = sorted(items, key=lambda row: (-key(row), row['candidate_id']))
            positives = sum(target(r) == 2 for r in ranked)
            p1.append(float(target(ranked[0]) == 2))
            if positives:
                first = next(i for i, row in enumerate(ranked, 1) if target(row) == 2)
                reciprocal.append(1 / first)
                r1.append(float(target(ranked[0]) == 2) / positives)
            gains = [2 ** target(row) - 1 for row in ranked]
            ideal = sorted(gains, reverse=True)
            dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
            idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
            if idcg: ndcg.append(dcg / idcg)
        avg = lambda xs: sum(xs) / len(xs) if xs else None
        results[method] = {'positive_queries': len(reciprocal), 'mrr': avg(reciprocal),
                           'precision_at_1': avg(p1), 'recall_at_1': avg(r1),
                           'ndcg_at_3': avg(ndcg), 'ndcg_queries': len(ndcg)}
    return {'queries': len(groups), 'candidates': len(rows),
            'candidate_count_distribution': {str(k): sum(len(v) == k for v in groups.values()) for k in sorted({len(v) for v in groups.values()})},
            'label_source': 'teacher_unreviewed',
            'limitations': 'Only the selected three already-collected chunks per query in held-out documents; not full Qdrant Recall@5/10. BGE then Laya reranks all three and therefore matches Laya ordering.',
            'metrics': results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = run(a.manifest, a.base, a.pilot)
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
