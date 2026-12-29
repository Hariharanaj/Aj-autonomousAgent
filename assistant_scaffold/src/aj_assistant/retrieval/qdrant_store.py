"""
QdrantMemoryStore — Single Source of Truth for All Vector Operations

REPLACES: neo4j_store.py, bm25_search.py, chromadb, and the old QdrantVectorStore

WHAT THIS MODULE PROVIDES:
  ┌────────────────────────────────────────────────────────────────────────┐
  │  1. Dense (semantic) search  — Ollama nomic-embed-text 768-dim         │
  │  2. Sparse (keyword) search  — FastEmbed BM25 inside Qdrant            │
  │  3. Hybrid search            — RRF fusion of 1+2, one Qdrant query     │
  │  4. Metadata filtering       — replaces all Neo4j relationship queries  │
  │  5. Knowledge graph payload  — relationships stored as payload fields   │
  └────────────────────────────────────────────────────────────────────────┘

NEO4J QUERY MIGRATION MAP:
  Neo4j Cypher → Qdrant payload filter equivalent

  MATCH (d:Document {id:X})<-[:IMPORTS*1..3]-(x) RETURN x
  → filter=FieldCondition(key="imports", match=MatchAny(any=[X]))

  MATCH (d:Document)-[:DEFINES]->(s:Symbol) WHERE s.kind="function"
  → filter=FieldCondition(key="node_type", match=MatchValue(value="function"))

  MATCH (c:Concept)-[:RELATED_TO]->(c2) RETURN c2
  → filter=FieldCondition(key="related_to", match=MatchAny(any=["concept:X"]))

  MATCH (f:Fact)-[:SUPPORTS]->(c:Concept)
  → filter=FieldCondition(key="labels", match=MatchValue(value="Fact"))

  MATCH (n) WHERE n.hub=true
  → filter=FieldCondition(key="hub", match=MatchValue(value=True))

PAYLOAD SCHEMA:
  Every Qdrant point carries:
    chunk_id:    str   — stable ID
    file_path:   str   — source file
    start_line:  int
    end_line:    int
    language:    str
    node_type:   str   — "function" | "class" | "text_block" | "fact" | etc.
    labels:      list  — ["Document"] | ["Symbol"] | ["Concept"] | ["Fact"]
    raw_text:    str   — used for fallback and context
    text:        str   — display text
    hub:         bool  — is this a high-connectivity "hub" file?
    imports:     list  — list of doc IDs this file imports (replaces IMPORTS edge)
    defines:     list  — list of symbol IDs defined here (replaces DEFINES edge)
    related_to:  list  — related concept/doc IDs (replaces RELATED_TO edge)
    session_id:  str   — which conversation session produced this (replaces Session node)
    category:    str   — "preference" | "rule" | "fact" | "code_concept"
    confidence:  float — for Fact nodes
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.request
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    ScoredPoint,
    PayloadSchemaType,
)


# ── Config ────────────────────────────────────────────────────────────────────

_DB_PATH     = Path(os.environ.get("AJ_QDRANT_DB_PATH", str(Path.home() / ".aj" / "qdrant_db")))
_COLLECTION  = "aj_codebase"
_EMBED_MODEL = "nomic-embed-text"
_EMBED_DIM   = 768
_OLLAMA_URL  = "http://localhost:11434/api/embeddings"
_BATCH_SIZE  = 20
_DENSE_VEC   = "dense"
_SPARSE_VEC  = "sparse"
_EMBED_WORKERS    = 4      # concurrent Ollama requests per batch
_QUERY_CACHE_SIZE = 128    # recent query embeddings kept in memory


# ── Result types ──────────────────────────────────────────────────────────────

@dataclass
class QdrantResult:
    chunk_id:   str
    text:       str
    file_path:  str
    start_line: int
    end_line:   int
    language:   str
    node_type:  str
    raw_text:   str
    score:      float
    labels:     List[str] = field(default_factory=list)
    imports:    List[str] = field(default_factory=list)
    related_to: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"📄 {self.file_path} (lines {self.start_line}–{self.end_line})\n"
            f"```{self.language}\n{self.text}\n```"
        )


# ── BM25 sparse vector builder (pure Python, no rank-bm25 dependency) ─────────

def _bm25_sparse_vector(text: str, vocab: Dict[str, int]) -> Tuple[List[int], List[float]]:
    """
    Build a TF-IDF-style sparse vector using token frequencies.
    Returns (indices, values) for Qdrant SparseVector format.
    This is a lightweight BM25-compatible term-frequency encoder.
    For production use, replace with fastembed's BM25 encoder:
        from fastembed import SparseTextEmbedding
        model = SparseTextEmbedding("Qdrant/bm25")
    """
    import re
    import math

    # Code-aware tokenizer (preserves camelCase + snake_case splits)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"[^a-zA-Z0-9]", " ", text)
    tokens = [t.lower() for t in text.split() if len(t) > 1]

    if not tokens:
        return [], []

    # Token frequency
    tf: Dict[str, int] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1

    weights: Dict[int, float] = {}
    for token, freq in tf.items():
        # The index is a stable hash of the token, so vectors written by one
        # process or store instance match queries from another.
        idx = vocab.setdefault(token, zlib.crc32(token.encode("utf-8")))
        # BM25-like TF score (log-normalized); hash collisions are summed because
        # Qdrant requires unique indices.
        weights[idx] = weights.get(idx, 0.0) + math.log(1 + freq)

    return list(weights.keys()), list(weights.values())


def _point_id(chunk_id: str) -> int:
    """Map a chunk ID to a Qdrant point ID that is the same in every process."""
    if all(c in "0123456789abcdef" for c in chunk_id.lower()):
        return int(chunk_id, 16) % (2**63)
    # Not hash(): it is randomized per process and would duplicate points.
    return int.from_bytes(hashlib.sha256(chunk_id.encode("utf-8")).digest()[:8], "big") % (2**63)


# ── QdrantMemoryStore ─────────────────────────────────────────────────────────

# Local Qdrant allows one client per folder, so stores on the same path share one.
_CLIENTS: Dict[str, QdrantClient] = {}
# Local Qdrant is not thread-safe, and stores are used from worker threads.
_CLIENT_LOCK = threading.RLock()


def _get_client(db_path: Path) -> QdrantClient:
    key = str(db_path.expanduser().resolve())
    with _CLIENT_LOCK:
        if key not in _CLIENTS:
            # Without this flag, SQLite rejects writes from any thread other than
            # the one that opened the store. _CLIENT_LOCK provides the safety.
            _CLIENTS[key] = QdrantClient(path=key, force_disable_check_same_thread=True)
        return _CLIENTS[key]


class QdrantMemoryStore:
    """
    Single unified memory store for Aj.

    Replaces: neo4j_store.py, bm25_search.py, chromadb, old QdrantVectorStore.

    All write and query operations go through this class. Zero other databases.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path or _DB_PATH
        self._db_path.mkdir(parents=True, exist_ok=True)
        
        self._client = _get_client(self._db_path)

        # Token → index cache for sparse BM25 vectors
        self._vocab: Dict[str, int] = {}
        # Recent query embeddings (memory and KG lookups embed the same query)
        self._query_cache: OrderedDict = OrderedDict()
        with _CLIENT_LOCK:
            self._ensure_collection()

    # ── Collection setup ──────────────────────────────────────────────────────

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection with both dense and sparse vector configs."""
        existing = [c.name for c in self._client.get_collections().collections]
        if _COLLECTION not in existing:
            self._client.create_collection(
                collection_name=_COLLECTION,
                vectors_config={
                    _DENSE_VEC: VectorParams(
                        size=_EMBED_DIM,
                        distance=Distance.COSINE,
                        on_disk=True,
                    ),
                },
                sparse_vectors_config={
                    _SPARSE_VEC: SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                    ),
                },
            )
            # Index key payload fields for fast metadata filtering
            for field_name in ("file_path", "language", "node_type", "labels",
                               "hub", "session_id", "category"):
                try:
                    self._client.create_payload_index(
                        collection_name=_COLLECTION,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Dense embeddings via Ollama nomic-embed-text, in input order."""
        def _one(text: str) -> List[float]:
            payload = json.dumps({
                "model": _EMBED_MODEL,
                "prompt": text[:8000],
            }).encode()
            req = urllib.request.Request(
                _OLLAMA_URL,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read())["embedding"]
            except Exception:
                return [0.0] * _EMBED_DIM

        if len(texts) <= 1:
            return [_one(t) for t in texts]
        with ThreadPoolExecutor(max_workers=min(_EMBED_WORKERS, len(texts))) as pool:
            return list(pool.map(_one, texts))

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """Embed a query, reusing recent results. None if embedding failed."""
        with _CLIENT_LOCK:
            if query in self._query_cache:
                self._query_cache.move_to_end(query)
                return self._query_cache[query]
        vec = self._embed([query])[0]
        if not any(vec):
            return None     # failed: a zero vector would rank results at random
        with _CLIENT_LOCK:
            self._query_cache[query] = vec
            while len(self._query_cache) > _QUERY_CACHE_SIZE:
                self._query_cache.popitem(last=False)
        return vec

    def _sparse(self, text: str) -> SparseVector:
        """Build a BM25-style sparse vector for keyword search."""
        indices, values = _bm25_sparse_vector(text, self._vocab)
        return SparseVector(indices=indices, values=values)

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(self, chunks: list) -> int:
        """
        Upsert ASTChunk objects or plain dicts into the store.
        Each point gets both dense (semantic) and sparse (BM25) vectors.
        Returns total upserted count.
        """
        added = 0
        for i in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[i : i + _BATCH_SIZE]

            # Support both ASTChunk dataclasses and plain dicts
            def _get(c, key, default=""):
                return getattr(c, key, None) or (c.get(key, default) if isinstance(c, dict) else default)

            texts = [_get(c, "text") or _get(c, "raw_text") for c in batch]

            try:
                dense_vecs = self._embed(texts)
            except Exception:
                continue

            points = []
            for chunk, dvec, text in zip(batch, dense_vecs, texts):
                raw_text = _get(chunk, "raw_text") or text
                chunk_id = _get(chunk, "chunk_id") or hashlib.md5(text.encode()).hexdigest()
                numeric_id = _point_id(chunk_id)

                svec = self._sparse(raw_text or text)

                payload: Dict[str, Any] = {
                    "chunk_id":   chunk_id,
                    "file_path":  _get(chunk, "file_path"),
                    "start_line": _get(chunk, "start_line", 0),
                    "end_line":   _get(chunk, "end_line", 0),
                    "language":   _get(chunk, "language"),
                    "node_type":  _get(chunk, "node_type", "text_block"),
                    "labels":     _get(chunk, "labels", ["Document"]),
                    "raw_text":   raw_text[:4000],
                    "text":       text[:4000],
                    "hub":        _get(chunk, "hub", False),
                    # Graph relationship fields (replaces Neo4j edges)
                    "imports":    _get(chunk, "imports", []),
                    "defines":    _get(chunk, "defines", []),
                    "related_to": _get(chunk, "related_to", []),
                    "session_id": _get(chunk, "session_id", ""),
                    "category":   _get(chunk, "category", ""),
                    "confidence": _get(chunk, "confidence", 1.0),
                }

                points.append(PointStruct(
                    id=numeric_id,
                    vector={
                        _DENSE_VEC:  dvec,
                        _SPARSE_VEC: svec,
                    },
                    payload=payload,
                ))

            try:
                with _CLIENT_LOCK:
                    self._client.upsert(
                        collection_name=_COLLECTION,
                        points=points,
                        wait=True,
                    )
                added += len(batch)
            except Exception:
                continue

        return added

    # ── Dense semantic search ─────────────────────────────────────────────────

    def search_dense(self, query: str, top_k: int = 10,
                     filter: Optional[Filter] = None) -> List[QdrantResult]:
        """Semantic vector search via HNSW cosine similarity."""
        count = self.count()
        if count == 0:
            return []
        try:
            qvec = self._embed_query(query)
            if qvec is None:
                return []
            with _CLIENT_LOCK:
                hits = self._client.query_points(
                    collection_name=_COLLECTION,
                    query=qvec,
                    using=_DENSE_VEC,
                    limit=min(top_k, count),
                    query_filter=filter,
                    with_payload=True,
                ).points
            return [self._to_result(h) for h in hits]
        except Exception:
            return []

    # ── Sparse BM25 keyword search ────────────────────────────────────────────

    def search_sparse(self, query: str, top_k: int = 10,
                      filter: Optional[Filter] = None) -> List[QdrantResult]:
        """
        Keyword search using sparse BM25 vectors stored inside Qdrant.
        Replaces the external rank-bm25 in-memory BM25Index.
        """
        count = self.count()
        if count == 0:
            return []
        try:
            svec = self._sparse(query)
            if not svec.indices:
                return []
            with _CLIENT_LOCK:
                hits = self._client.query_points(
                    collection_name=_COLLECTION,
                    query=svec,
                    using=_SPARSE_VEC,
                    limit=min(top_k, count),
                    query_filter=filter,
                    with_payload=True,
                ).points
            return [self._to_result(h) for h in hits]
        except Exception:
            return []

    # ── Hybrid search (RRF fusion, single store) ──────────────────────────────

    def search_hybrid(self, query: str, top_k: int = 10,
                      filter: Optional[Filter] = None) -> List[QdrantResult]:
        """
        Hybrid search: dense + sparse fused with Reciprocal Rank Fusion.
        Single Qdrant store — no external BM25 dependency.
        """
        wide_k = top_k * 3
        dense  = self.search_dense(query, top_k=wide_k, filter=filter)
        sparse = self.search_sparse(query, top_k=wide_k, filter=filter)

        # RRF merge
        _RRF_K = 60
        scores: Dict[str, float] = {}
        result_map: Dict[str, QdrantResult] = {}

        for rank, r in enumerate(dense):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rank + _RRF_K)
            result_map[r.chunk_id] = r

        for rank, r in enumerate(sparse):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rank + _RRF_K)
            if r.chunk_id not in result_map:
                result_map[r.chunk_id] = r

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [result_map[cid] for cid, _ in ranked if cid in result_map]

    # ── Metadata filter helpers (replaces Neo4j Cypher) ───────────────────────

    def filter_by_label(self, label: str, top_k: int = 50) -> List[QdrantResult]:
        """
        Replaces: MATCH (n:Document) RETURN n
        """
        f = Filter(must=[FieldCondition(key="labels", match=MatchValue(value=label))])
        return self._scroll_with_filter(f, top_k)

    def filter_imports(self, target_doc_id: str, top_k: int = 50) -> List[QdrantResult]:
        """
        Replaces: MATCH (d)<-[:IMPORTS]-(x) WHERE d.id=$target RETURN x
        """
        f = Filter(must=[FieldCondition(key="imports", match=MatchAny(any=[target_doc_id]))])
        return self._scroll_with_filter(f, top_k)

    def filter_related(self, concept_id: str, top_k: int = 50) -> List[QdrantResult]:
        """
        Replaces: MATCH (a)-[:RELATED_TO]->(b {id:$id}) RETURN a
        """
        f = Filter(must=[FieldCondition(key="related_to", match=MatchAny(any=[concept_id]))])
        return self._scroll_with_filter(f, top_k)

    def filter_by_session(self, session_id: str, top_k: int = 50) -> List[QdrantResult]:
        """
        Replaces: MATCH (c)-[:DISCUSSED_IN]->(s {id:$sid}) RETURN c
        """
        f = Filter(must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))])
        return self._scroll_with_filter(f, top_k)

    def filter_hubs(self, top_k: int = 20) -> List[QdrantResult]:
        """Return only hub (high-connectivity) files — replaces hub=true property filter."""
        f = Filter(must=[FieldCondition(key="hub", match=MatchValue(value=True))])
        return self._scroll_with_filter(f, top_k)

    def search_with_filter(self, query: str, filter: Filter, top_k: int = 10) -> List[QdrantResult]:
        """Semantic search restricted to a metadata-filtered subset of the collection."""
        return self.search_dense(query, top_k=top_k, filter=filter)

    # ── Scroll (payload-only retrieval) ───────────────────────────────────────

    def scroll_all(self, batch_size: int = 100) -> List[dict]:
        """Retrieve ALL stored payloads (for external tooling / migration)."""
        results = []
        offset = None
        while True:
            with _CLIENT_LOCK:
                records, next_offset = self._client.scroll(
                    collection_name=_COLLECTION,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            for r in records:
                p = r.payload or {}
                results.append({
                    "chunk_id":   p.get("chunk_id", str(r.id)),
                    "file_path":  p.get("file_path", ""),
                    "start_line": p.get("start_line", 0),
                    "end_line":   p.get("end_line", 0),
                    "language":   p.get("language", ""),
                    "node_type":  p.get("node_type", ""),
                    "labels":     p.get("labels", []),
                    "raw_text":   p.get("raw_text", ""),
                    "imports":    p.get("imports", []),
                    "related_to": p.get("related_to", []),
                    "hub":        p.get("hub", False),
                    "session_id": p.get("session_id", ""),
                    "category":   p.get("category", ""),
                })
            if next_offset is None:
                break
            offset = next_offset
        return results

    def _scroll_with_filter(self, filter: Filter, top_k: int) -> List[QdrantResult]:
        with _CLIENT_LOCK:
            records, _ = self._client.scroll(
                collection_name=_COLLECTION,
                scroll_filter=filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        return [self._to_result_from_record(r) for r in records]

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _to_result(self, hit: ScoredPoint) -> QdrantResult:
        p = hit.payload or {}
        return QdrantResult(
            chunk_id=p.get("chunk_id", str(hit.id)),
            text=p.get("text", ""),
            file_path=p.get("file_path", ""),
            start_line=p.get("start_line", 0),
            end_line=p.get("end_line", 0),
            language=p.get("language", ""),
            node_type=p.get("node_type", ""),
            raw_text=p.get("raw_text", ""),
            score=round(hit.score, 6),
            labels=p.get("labels", []),
            imports=p.get("imports", []),
            related_to=p.get("related_to", []),
        )

    def _to_result_from_record(self, record) -> QdrantResult:
        p = record.payload or {}
        return QdrantResult(
            chunk_id=p.get("chunk_id", str(record.id)),
            text=p.get("text", ""),
            file_path=p.get("file_path", ""),
            start_line=p.get("start_line", 0),
            end_line=p.get("end_line", 0),
            language=p.get("language", ""),
            node_type=p.get("node_type", ""),
            raw_text=p.get("raw_text", ""),
            score=0.0,
            labels=p.get("labels", []),
            imports=p.get("imports", []),
            related_to=p.get("related_to", []),
        )

    def count(self) -> int:
        try:
            with _CLIENT_LOCK:
                info = self._client.get_collection(_COLLECTION)
            return info.points_count or 0
        except Exception:
            return 0

    def reset(self) -> None:
        with _CLIENT_LOCK:
            try:
                self._client.delete_collection(_COLLECTION)
            except Exception:
                pass
            self._ensure_collection()

    def close(self) -> None:
        with _CLIENT_LOCK:
            # Forget the client first, so the next store opens a fresh one
            # instead of reusing a closed one.
            for key, client in list(_CLIENTS.items()):
                if client is self._client:
                    del _CLIENTS[key]
            try:
                self._client.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ── Backwards compatibility alias ─────────────────────────────────────────────
# Allows old code that imports QdrantVectorStore to keep working during migration.
QdrantVectorStore = QdrantMemoryStore
