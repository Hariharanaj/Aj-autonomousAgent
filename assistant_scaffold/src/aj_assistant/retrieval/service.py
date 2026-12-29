"""
RetrievalService — Qdrant Hybrid Search (Semantic + BM25 + ColBERT)

Single public interface the orchestrator uses to query Aj's knowledge bank.
Pipeline: Qdrant HNSW dense + sparse BM25 (in Qdrant) → ColBERT reranking.
"""

from typing import List
from pathlib import Path

from aj_assistant.retrieval.indexer import CodebaseIndexer
from aj_assistant.retrieval.hybrid_search import HybridSearchEngine


class RetrievalService:
    """
    Public interface for Aj's semantic code memory.

    Internally runs the full three-stage retrieval:
      1. Qdrant dense search  (Rust HNSW, semantic)
      2. BM25 keyword search  (exact token match)
      3. ColBERT reranking    (neural, per-token late interaction)
    """

    def __init__(self) -> None:
        self._indexer = CodebaseIndexer()
        # HybridSearchEngine now takes QdrantMemoryStore directly
        self._hybrid  = HybridSearchEngine(self._indexer._store)

        if self._indexer.count() > 0:
            print(f"  ✅ Qdrant store: {self._indexer.count()} chunks indexed")

    # ── Search ────────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5) -> List[dict]:
        """
        Full three-stage retrieval. Returns plain dicts for JSON serialization.
        """
        if not query.strip():
            return []

        results = self._hybrid.search(query, top_k=top_k)

        return [
            {
                "source":        r.file_path,
                "lines":         f"{r.start_line}–{r.end_line}",
                "language":      r.language,
                "node_type":     r.node_type,
                "rerank_score":  r.rerank_score,
                "vector_score":  r.vector_score,
                "bm25_rank":     r.bm25_rank,
                "snippet":       r.text,
            }
            for r in results
        ]

    def format_context(self, query: str, top_k: int = 5) -> str:
        """
        Returns a markdown context block ready for LLM prompt injection.
        Falls back to Qdrant-only if BM25 or ColBERT are unavailable.
        """
        if not query.strip():
            return ""

        # If nothing indexed yet — return empty
        if not self.is_indexed():
            return ""

        return self._hybrid.format_context(query, top_k=top_k)

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_project(self, path: str, verbose: bool = True) -> dict:
        """
        Index an entire project into Qdrant (dense + sparse BM25 vectors).
        BM25 is stored at upsert time — no separate rebuild needed.
        """
        stats = self._indexer.index_project(path, verbose=verbose)
        stats["bm25_chunks"] = self._indexer.count()

        if verbose:
            reranker_status = (
                "✅ ready" if self._hybrid.reranker_available else "⚠️  not loaded"
            )
            print(f"  📊 Indexed: {stats['bm25_chunks']} chunks | ColBERT reranker: {reranker_status}")

        return stats

    def index_document(self, name: str, text: str) -> int:
        """Index one already-parsed document. Returns the number of chunks stored."""
        return self._indexer.index_document(name, text)

    # ── Utilities ─────────────────────────────────────────────────────────────

    @property
    def db_path(self) -> Path:
        return self._indexer._store._db_path

    def count(self) -> int:
        return self._indexer.count()

    def reset(self) -> None:
        self._indexer.reset()
        self._hybrid = HybridSearchEngine(self._indexer._store)

    def is_indexed(self) -> bool:
        return self._indexer.count() > 0
