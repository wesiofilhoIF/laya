from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import laya
import psutil


def classification(rows, predictions):
    matrix = [[0] * 3 for _ in range(3)]
    suff = Counter()
    for row, result in zip(rows, predictions):
        true = row['expected']['relevance']
        probs = result['answers']['relevance']['probabilities']
        predicted = int(max(probs, key=lambda k: (probs[k], k)))
        matrix[true][predicted] += 1
        actual = row['expected']['sufficient']
        guess = result['answers']['sufficient']['noul'] >= 0.5
        suff['tp' if actual and guess else 'fn' if actual else 'fp' if guess else 'tn'] += 1
    tp, fp, fn = (suff[k] for k in ('tp', 'fp', 'fn'))
    return {'count': len(rows), 'relevance_confusion_true_by_pred': matrix,
            'relevance_accuracy': sum(matrix[i][i] for i in range(3)) / len(rows) if rows else None,
            'direct_positive_false_negatives': sum(matrix[2][:2]),
            'sufficiency': dict(suff), 'sufficiency_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def run(model, path, manifest, device, batch_size, max_len, onnx_path=None, threads=None, predictions_out=None):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    meta = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows or len(rows) != len(meta) or any(r['questions'] != rows[0]['questions'] for r in rows):
        raise ValueError('dataset and manifest must align and share one question schema')
    if any(hashlib.sha256(row['state'].encode('utf-8')).hexdigest() != m.get('state_sha256')
           for row, m in zip(rows, meta)):
        raise ValueError('dataset and manifest state hashes do not align')
    agent = laya.load(model, device=device, backend='onnx', onnx_path=onnx_path) if onnx_path else laya.load(model, device=device)
    if onnx_path and threads:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        agent.session = ort.InferenceSession(onnx_path, sess_options=options, providers=['CPUExecutionProvider'])
    preds, times = [], []
    peak_rss = psutil.Process().memory_info().rss
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        start = time.perf_counter()
        result = agent.predict_batch([r['state'] for r in batch], rows[0]['questions'], batch_size=batch_size, max_len=max_len)
        times.append(time.perf_counter() - start)
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss)
        preds.extend(result)
    result = classification(rows, preds)
    if predictions_out:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open('w', encoding='utf-8') as handle:
            for row, info, prediction in zip(rows, meta, preds):
                handle.write(json.dumps({'candidate_id': info['candidate_id'], 'query_id': info['query_id'],
                                         'language': info['language'], 'expected': row['expected'],
                                         'relevance_probabilities': prediction['answers']['relevance']['probabilities'],
                                         'sufficient_probability': prediction['answers']['sufficient']['noul'],
                                         'truncated': bool(prediction['usage'].get('truncated'))}) + '\n')
    result.update({'model': model, 'device': device, 'onnx_path': onnx_path, 'threads': threads, 'batch_size': batch_size, 'max_len': max_len,
                   'providers': agent.session.get_providers() if onnx_path else None,
                   'peak_sampled_rss_mib': round(peak_rss / 1048576, 1),
                   'teacher_labels': True, 'human_validated': False,
                   'truncated_states': sum(bool(x['usage'].get('truncated')) for x in preds),
                   'batch_latency_s': times,
                   'by_language': {lang: classification([rows[i] for i in range(len(rows)) if meta[i]['language'] == lang],
                                                         [preds[i] for i in range(len(rows)) if meta[i]['language'] == lang])
                                   for lang in sorted({m['language'] for m in meta})}})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--max-len', type=int, default=512)
    p.add_argument('--onnx-path', default=None)
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--predictions-out', type=Path, default=None)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = run(args.model, args.data, args.manifest, args.device, args.batch_size, args.max_len, args.onnx_path, args.threads, args.predictions_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
