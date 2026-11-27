import time

class SearchPipeline:
    def __init__(self, embedder, vector_store, reranker, collector=None, laya_shadow=None):
        self.embedder, self.vector_store, self.reranker, self.collector = embedder, vector_store, reranker, collector
        self.laya_shadow = laya_shadow

    def search_knowledge(self, query, area=None, tag=None, limit=10, score_threshold=0.3, rerank=True, min_rerank_score=None):
        if not query or not query.strip():
            return {'results': [], 'count': 0, 'query': query}
        started = time.time()
        vector = self.embedder.embed(query[:2000])
        if vector is None:
            return {'results': [], 'count': 0, 'query': query, 'error': 'Embedding server (:8165) unavailable'}
        conditions = []
        if area: conditions.append({'key': 'area', 'match': {'value': area}})
        if tag: conditions.append({'key': 'tags', 'match': {'value': tag}})
        try:
            results = self.vector_store.search(vector, filters={'must': conditions} if conditions else None, limit=min(max(limit * 4, 20), 60) if rerank else limit, score_threshold=score_threshold)
            if rerank and results:
                ranked = self.reranker.rank(query, results)
                if ranked is not None:
                    results = ranked
                    if min_rerank_score is not None:
                        results = [r for r in results if r.get('rerank_score', float('-inf')) >= min_rerank_score]
            results = results[:limit]
            if self.laya_shadow:
                try:
                    self.laya_shadow.submit(query, results)
                except Exception:
                    pass  # shadow failures must not affect retrieval
            latency = round((time.time() - started) * 1000, 1)
            query_id = None
            if self.collector:
                try:
                    query_id = self.collector.log_query(query[:2000], [{'text': r.get('text', ''), 'source': r.get('path', ''), 'score': r.get('score', 0), 'rerank_score': r.get('rerank_score', 0)} for r in results], latency)
                except Exception:
                    pass
            return {'results': results, 'count': len(results), 'query': query, 'query_id': query_id, 'latency_ms': latency}
        except Exception as exc:
            return {'results': [], 'count': 0, 'query': query, 'error': str(exc)}
