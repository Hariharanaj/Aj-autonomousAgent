"""
Hybrid Search Engine — Qdrant-Native (No External BM25)

ARCHITECTURE (simplified from 3-stage to 2-stage):
  ┌────────────────────────────────────────────────────────────────────┐
  │ Stage 1 — Qdrant Hybrid Retrieval                                  │
  │  ├── Dense vector search  (nomic-embed-text, semantic meaning)     │
  │  └── Sparse vector search (BM25 inside Qdrant, exact token match)  │
  │  └── RRF fusion inside QdrantMemoryStore                           │
  │                                                                    │
  │ Stage 2 — ColBERT Cross-Encoder Reranking (optional, best-effort)  │
  └────────────────────────────────────────────────────────────────────┘

REMOVED: external rank-bm25, BM25Index class, separate BM25 corpus rebuild.
REMOVED: ChromaDB dependency.
REPLACED: All Neo4j traversal queries → QdrantMemoryStore.filter_*() methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from aj_assistant.retrieval.qdrant_store import QdrantMemoryStore, QdrantResult
from aj_assistant.retrieval.colbert_reranker import ColBERTReranker, RerankResult
from qdrant_client.models import Filter


# ── HybridResult ──────────────────────────────────────────────────────────────

@dataclass
class HybridResult:
    """Intermediate result from RRF merge (pre-reranking). For internal use."""
    chunk_id:   str
    file_path:  str
    start_line: int
    end_line:   int
    language:   str
    node_type:  str
    text:       str
    raw_text:   str
    rrf_score:  float
    score:      float   # alias for ColBERT reranker compatibility
    vector_rank: int = -1
    bm25_rank:   int = -1


# ── Hybrid Search Engine ──────────────────────────────────────────────────────

class HybridSearchEngine:
    """
    Two-stage retrieval: Qdrant hybrid search → ColBERT reranking.

    The BM25 stage now runs inside Qdrant via sparse vectors — no separate
    BM25Index, no rank-bm25, no corpus rebuild needed.

    Usage:
        store  = QdrantMemoryStore()
        engine = HybridSearchEngine(store)
        results = engine.search("dispatch_intent", top_k=5)
        context = engine.format_context("dispatch_intent", top_k=5)
    """

    def __init__(self, store: QdrantMemoryStore) -> None:
        self._store    = store
        self._reranker = ColBERTReranker()

    # ── Stage 1 ───────────────────────────────────────────────────────────────

    def search(
        self,
        query:  str,
        top_k:  int = 5,
        filter: Optional[Filter] = None,
    ) -> List[RerankResult]:
        """
        Full two-stage hybrid retrieval:
          1. Qdrant hybrid (dense + sparse BM25) with RRF fusion
          2. ColBERT cross-encoder reranking (graceful fallback to RRF order)
        """
        # Stage 1: Qdrant-native hybrid search (returns RRF-merged results)
        candidates = self._store.search_hybrid(query, top_k=top_k * 3, filter=filter)

        if not candidates:
            return []

        # Convert to HybridResult for ColBERT reranker input
        hybrid_candidates = [
            HybridResult(
                chunk_id=r.chunk_id,
                file_path=r.file_path,
                start_line=r.start_line,
                end_line=r.end_line,
                language=r.language,
                node_type=r.node_type,
                text=r.text,
                raw_text=r.raw_text,
                rrf_score=r.score,
                score=r.score,
            )
            for r in candidates
        ]

        # Stage 2: ColBERT reranking
        return self._reranker.rerank(query, hybrid_candidates, top_k=top_k)

    def format_context(self, query: str, top_k: int = 5) -> str:
        """Format search results as a markdown context block for LLM injection."""
        results = self.search(query, top_k=top_k)
        if not results:
            return ""

        lines = ["### Relevant codebase context (Qdrant Hybrid + ColBERT):\n"]
        for r in results:
            lines.append(
                f"**File**: `{r.file_path}` | "
                f"lines {r.start_line}–{r.end_line} | "
                f"rerank={r.rerank_score:.3f}"
            )
            lines.append(f"```{r.language}\n{r.text}\n```\n")

        return "\n".join(lines)

    # ── BM25 compat shim (no-op — BM25 now lives inside Qdrant) ──────────────

    def rebuild_bm25(self) -> int:
        """
        No-op shim for callers that previously called rebuild_bm25().
        BM25 sparse vectors are now stored in Qdrant at upsert time — no
        separate rebuild step is needed.
        Returns the current point count so callers can log progress.
        """
        return self._store.count()

    @property
    def bm25_size(self) -> int:
        """Returns total indexed point count (BM25 is now inside Qdrant)."""
        return self._store.count()

    @property
    def reranker_available(self) -> bool:
        return self._reranker.is_available
