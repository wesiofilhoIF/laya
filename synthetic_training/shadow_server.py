"""Persistent loopback-only CPU shadow service; no production filtering."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import laya
import onnxruntime as ort

from .privacy import redact_sensitive
from .teacher_labeler import make_state

log = logging.getLogger(__name__)
MAX_BYTES = 256_000


class Scorer:
    def __init__(self, model: Path, onnx_path: Path, threads: int):
        if threads < 1:
            raise ValueError('threads must be positive')
        self.questions = json.loads((model / 'questions.json').read_text())
        # ONNXAgent otherwise auto-selects a CUDA provider if one is installed.
        with patch.object(ort, 'get_available_providers', return_value=['CPUExecutionProvider']):
            self.agent = laya.load(str(model.resolve()), device='cpu', backend='onnx', onnx_path=str(onnx_path.resolve()))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.agent.session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=['CPUExecutionProvider'])
        self.lock = threading.Lock()
        with (model / 'model.safetensors').open('rb') as weights:
            self.version = hashlib.file_digest(weights, 'sha256').hexdigest()[:16]

    def score(self, request):
        query, results = request.get('query'), request.get('results')
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError('invalid query')
        if not isinstance(results, list) or len(results) > 20 or not all(isinstance(x, dict) for x in results):
            raise ValueError('invalid results')
        threshold = float(request.get('threshold', 0.5))
        if not 0 <= threshold <= 1:
            raise ValueError('invalid threshold')
        states = []
        for hit in results:
            tags = hit.get('tags') or []
            if not isinstance(tags, list):
                tags = []
            item = {'query': redact_sensitive(query), 'language': 'pt',
                    'candidate_title': redact_sensitive(str(hit.get('title') or '')),
                    'candidate_area': redact_sensitive(str(hit.get('area') or '')),
                    'candidate_tags': [redact_sensitive(str(x)) for x in tags[:30]],
                    'candidate_text': str(hit.get('text') or '')[:1200]}
            states.append(make_state(item))
        if not states:
            return {'model_version': self.version, 'scores': [], 'below_threshold': 0}
        with self.lock:
            outputs = self.agent.predict_batch(states, self.questions, batch_size=4, max_len=512)
        scores = [{'relevance_probabilities': x['answers']['relevance']['probabilities'],
                   'sufficient_probability': x['answers']['sufficient']['noul'],
                   'truncated': bool(x['usage'].get('truncated'))} for x in outputs]
        return {'model_version': self.version, 'scores': scores,
                'below_threshold': sum(x['sufficient_probability'] < threshold for x in scores)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--onnx', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    scorer = Scorer(args.model, args.onnx, args.threads)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if self.path != '/score' or not 0 < length <= MAX_BYTES:
                    raise ValueError('invalid request')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('invalid request')
                response = scorer.score(payload)
                status = 200
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                response, status = {'error': 'invalid request'}, 400
            except Exception as exc:
                log.warning('shadow inference failed: %s', type(exc).__name__)
                response, status = {'error': 'inference unavailable'}, 503
            body = json.dumps(response).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # do not log request contents

    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
