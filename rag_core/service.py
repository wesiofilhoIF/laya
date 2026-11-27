from .adapters import MarkdownChunker, LlamaCppEmbedder, QdrantVectorStore, BgeHttpReranker, SQLiteCollector, ObsidianVaultStore
from .index_pipeline import IndexPipeline
from .search_pipeline import SearchPipeline
from .laya_shadow import from_environment
import logging
import indexer

class RagService:
    def __init__(self, search, index, vault, collector, vector_store):
        self.search_pipeline, self.index_pipeline = search, index
        self.vault, self.collector, self.vector_store = vault, collector, vector_store

    def search_knowledge(self, *args, **kwargs): return self.search_pipeline.search_knowledge(*args, **kwargs)
    def index_single_file(self, rel_path): return self.index_pipeline.index_single_file(rel_path)
    def bulk_index_vault(self, area=None): return self.index_pipeline.bulk_index_vault(area)
    def search_by_area(self, area, query=None, limit=100, *, source='vault'):
        if source == 'vault': return self.vault.search_by_area(area, query, limit)
        if source != 'qdrant': raise ValueError(f'Fonte desconhecida: {source}')
        if query is not None: raise ValueError('Filtro textual não suportado para pontos Qdrant')
        try:
            points = self.vector_store.scroll_area(area, limit)
            return {'results': points, 'count': len(points), 'area': area}
        except Exception as exc:
            return {'results': [], 'count': 0, 'error': str(exc)}


def build_rag_service(vault_path=None, collection_name=None, qdrant_url=None):
    embedder = LlamaCppEmbedder()
    store = QdrantVectorStore(qdrant_url, collection_name)
    collector = SQLiteCollector()
    index = IndexPipeline(vault_path or indexer.VAULT_ROOT, MarkdownChunker(), embedder, store)
    vault = ObsidianVaultStore(vault_path, index)
    try:
        shadow = from_environment()
    except (TypeError, ValueError) as exc:
        logging.getLogger(__name__).warning('Laya shadow disabled: invalid configuration (%s)', type(exc).__name__)
        shadow = None
    return RagService(SearchPipeline(embedder, store, BgeHttpReranker(), collector, laya_shadow=shadow), index, vault, collector, store)
