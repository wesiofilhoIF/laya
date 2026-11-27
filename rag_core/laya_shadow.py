"""Optional local shadow scoring; never changes search results."""
import logging
import os
import queue
import threading
import time
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)


class LayaShadow:
    def __init__(self, url='http://127.0.0.1:18765/score', timeout=30.0, threshold=0.5, queue_size=4):
        parsed = urlsplit(url)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.username is not None or parsed.password is not None or not parsed.port):
            raise ValueError('Laya shadow endpoint must be loopback HTTP')
        if not 0 <= threshold <= 1:
            raise ValueError('shadow threshold must be between 0 and 1')
        self.url, self.timeout, self.threshold = url, timeout, threshold
        self._queue = queue.Queue(maxsize=queue_size)
        self._worker = threading.Thread(target=self._run, name='laya-shadow', daemon=True)
        self._worker.start()

    def submit(self, query, results):
        if not results:
            return
        # Copy only fields needed by the model; the worker never mutates search hits.
        hits = [{key: hit.get(key) for key in ('title', 'area', 'tags', 'text')} for hit in results]
        try:
            self._queue.put_nowait({'query': query, 'results': hits, 'threshold': self.threshold})
        except queue.Full:
            logger.warning('laya shadow skipped: queue full')

    def _run(self):
        while True:
            payload = self._queue.get()
            started = time.monotonic()
            try:
                response = httpx.post(self.url, json=payload, timeout=self.timeout)
                response.raise_for_status()
                data = response.json()
                if not isinstance(data.get('scores'), list) or len(data['scores']) != len(payload['results']):
                    raise ValueError('invalid score count')
                logger.info('laya shadow scored=%d elapsed_ms=%.1f version=%s below_threshold=%s',
                            len(data['scores']), (time.monotonic() - started) * 1000,
                            str(data.get('model_version', 'unknown'))[:100], data.get('below_threshold'))
            except Exception as exc:
                logger.warning('laya shadow fallback: %s', type(exc).__name__)
            finally:
                self._queue.task_done()


def from_environment():
    if os.environ.get('LAYA_SHADOW', '').lower() not in ('1', 'true', 'yes'):
        return None
    return LayaShadow(url=os.environ.get('LAYA_SHADOW_URL', 'http://127.0.0.1:18765/score'),
                      timeout=float(os.environ.get('LAYA_SHADOW_TIMEOUT', '30')),
                      threshold=float(os.environ.get('LAYA_SHADOW_THRESHOLD', '0.5')))
