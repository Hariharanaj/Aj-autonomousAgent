"""
Phase 2.5 — Codebase Indexer (Qdrant + AST Chunking)

ASYNC PERFORMANCE FIXES:
  - index_project() now parallelises file chunking with ProcessPoolExecutor
    so all CPU cores are used instead of single-threaded sequential chunking.
  - Added async_index_project() coroutine for use from async callers.
  - Chunking is embarrassingly parallel (each file is independent) so
    ProcessPoolExecutor gives near-linear speedup up to CPU count.

PIPELINE:
  index_project()
    ├── Walk directory (skip __pycache__, .venv, node_modules …)
    ├── ProcessPoolExecutor.map(chunk_file, paths)  ← PARALLELISED
    ├── qdrant_store.embed()  ← Ollama nomic-embed-text (local, private)
    └── qdrant_store.upsert() ← Rust HNSW write (on-disk, memory-efficient)

  search()
    ├── qdrant_store.search()  ← Rust HNSW cosine similarity
    └── Returns List[SearchResult] (same public API as before)
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict

# Phase 2.5: Qdrant backend
from aj_assistant.retrieval.qdrant_store import QdrantMemoryStore, QdrantResult

# Phase 2: AST Chunker (process-safe: no global state)
from aj_assistant.retrieval.ast_chunker import ASTChunk, chunk_file as ast_chunk_file, chunk_text


# ── Config ────────────────────────────────────────────────────────────────────

_SUPPORTED_EXTS = {
    # Code / text (existing)
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".go", ".rs", ".cpp", ".c", ".h",
    ".md", ".txt", ".yaml", ".yml", ".toml",
    ".json", ".html", ".css", ".scss",
    # Stage 1: Document types (parsed by ingestion.parser)
    ".pdf", ".xlsx", ".xls", ".docx", ".csv",
}

# Extensions that need the ingestion parser instead of AST chunker
_DOCUMENT_EXTS = {".pdf", ".xlsx", ".xls", ".docx", ".csv"}
# Image extensions — excluded from RAG (vision only)
_IMAGE_EXTS    = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}

_SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    "dist", "build", ".mypy_cache", ".eggs", ".pytest_cache",
    ".next", "out", "target",      # Next.js and Rust build output
}

# Tune: how many worker processes for parallel chunking (None = cpu_count)
_CHUNK_WORKERS: Optional[int] = None
# Below this many files, starting worker processes costs more than it saves.
_MIN_FILES_FOR_POOL = 200


# ── Public data models (unchanged surface API) ────────────────────────────────

@dataclass
class CodeChunk:
    """Legacy model — kept for backward compat. New code uses ASTChunk."""
    text: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            import hashlib
            raw = f"{self.file_path}:{self.start_line}:{self.end_line}"
            self.chunk_id = hashlib.md5(raw.encode()).hexdigest()[:12]


@dataclass
class SearchResult:
    """Public search result (same fields as before — API unchanged)."""
    chunk_id:   str
    text:       str
    file_path:  str
    start_line: int
    end_line:   int
    language:   str
    node_type:  str = "unknown"
    raw_text:   str = ""
    score:      float = 0.0

    def __str__(self) -> str:
        return (
            f"📄 {self.file_path} (lines {self.start_line}–{self.end_line})\n"
            f"```{self.language}\n{self.text}\n```"
        )


def _qdrant_to_search(q: QdrantResult) -> SearchResult:
    """Convert internal QdrantResult → public SearchResult."""
    return SearchResult(
        chunk_id=q.chunk_id,
        text=q.text,
        file_path=q.file_path,
        start_line=q.start_line,
        end_line=q.end_line,
        language=q.language,
        node_type=q.node_type,
        raw_text=q.raw_text,
        score=q.score,
    )


# ── Module-level worker function (must be top-level for pickle) ───────────────

def _chunk_file_worker(path_str: str) -> List[ASTChunk]:
    """
    Top-level function used by ProcessPoolExecutor.
    Must be module-level (not a method) to be picklable.
    """
    if Path(path_str).suffix.lower() in _DOCUMENT_EXTS:
        # Binary formats must go through the parser, not be read as text.
        from aj_assistant.ingestion.parser import parse_file
        doc = parse_file(path_str)
        if not doc.text or doc.metadata.get("error"):
            return []
        return chunk_text(doc.text, path_str)
    return ast_chunk_file(path_str)


def _collect_paths(root: Path) -> List[Path]:
    """Walk directory tree and collect all supported file paths."""
    paths: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not d.endswith(".egg-info")
        ]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix in _SUPPORTED_EXTS:
                paths.append(fpath)
    return paths


# ── CodebaseIndexer ───────────────────────────────────────────────────────────

class CodebaseIndexer:
    """
    Indexes your entire codebase using AST chunks + Qdrant vector store.

    Public API is identical to the old ChromaDB version.
    Now parallelises chunking across all CPU cores via ProcessPoolExecutor.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._store = QdrantMemoryStore(db_path=db_path)

    # ── Embedding passthrough ─────────────────────────────────────────────────

    def _embed(self, texts: list) -> list:
        return self._store._embed(texts)

    # ── Sync Indexing (ProcessPoolExecutor) ───────────────────────────────────

    def index_project(
        self,
        project_path: str,
        verbose: bool = True,
    ) -> Dict[str, int]:
        """
        Walk a project directory, AST-chunk every source file IN PARALLEL
        (ProcessPoolExecutor), embed with Ollama, and upsert into Qdrant.

        PERFORMANCE FIX: Was single-threaded sequential. Now fans out to
        all CPU cores using ProcessPoolExecutor.map() — near-linear speedup.

        Returns: {files_indexed, chunks_added, files_skipped}
        """
        root = Path(project_path).expanduser().resolve()
        if not root.exists():
            return {"error": f"Path not found: {project_path}"}

        paths = _collect_paths(root)
        all_files = len(paths)

        if not paths:
            return {"files_indexed": 0, "chunks_added": 0, "files_skipped": 0}

        stats: Dict[str, int] = {
            "files_indexed": 0,
            "chunks_added":  0,
            "files_skipped": all_files,
        }
        all_chunks: List[ASTChunk] = []

        if verbose:
            print(f"  🔍 Chunking {all_files} files (parallel, {_CHUNK_WORKERS or 'cpu_count'} workers)…")

        # ── PARALLELISED CHUNKING ─────────────────────────────────────────────
        # Each file is chunked in a separate process — no GIL, no shared state.
        # ProcessPoolExecutor is preferred over ThreadPoolExecutor here because
        # tree-sitter parsing is CPU-bound, not I/O-bound.
        path_strs = [str(p) for p in paths]
        if len(path_strs) < _MIN_FILES_FOR_POOL:
            results = [_chunk_file_worker(p) for p in path_strs]
        else:
            with ProcessPoolExecutor(max_workers=_CHUNK_WORKERS) as pool:
                results = list(pool.map(_chunk_file_worker, path_strs, chunksize=16))

        for chunks in results:
            if chunks:
                all_chunks.extend(chunks)
                stats["files_indexed"] += 1
                stats["files_skipped"] -= 1

        if not all_chunks:
            return stats

        if verbose:
            print(
                f"  📦 {len(all_chunks)} AST chunks from "
                f"{stats['files_indexed']} files → upserting into Qdrant …"
            )

        added = self._store.upsert(all_chunks)
        stats["chunks_added"] = added

        if verbose:
            print(f"  ✅ Qdrant upsert complete: {added}/{len(all_chunks)} chunks stored")

        return stats

    def index_document(self, name: str, text: str) -> int:
        """Chunk and store one already-parsed document. Returns chunks stored."""
        chunks = chunk_text(text, name)
        # Two different uploads can share a filename, so the ID covers the content.
        doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        for chunk in chunks:
            chunk.chunk_id = f"upload:{doc_hash}:{chunk.start_line}:{chunk.end_line}"
        return self._store.upsert(chunks)

    # ── Async Indexing (run in executor, non-blocking for FastAPI) ─────────────

    async def async_index_project(
        self,
        project_path: str,
        verbose: bool = True,
    ) -> Dict[str, int]:
        """
        Async wrapper for index_project().
        Runs the CPU-bound indexing in asyncio's default thread executor
        so it does not block the FastAPI event loop.

        Usage from an async endpoint:
            stats = await indexer.async_index_project(path)
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,   # default ThreadPoolExecutor (I/O wait for Qdrant upsert)
            lambda: self.index_project(project_path, verbose=verbose),
        )

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Dense vector search via Qdrant's Rust HNSW engine."""
        results = self._store.search_dense(query, top_k=top_k)
        return [_qdrant_to_search(r) for r in results]

    def scroll_all(self) -> List[dict]:
        return self._store.scroll_all()

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count(self) -> int:
        return self._store.count()

    def reset(self) -> None:
        self._store.reset()
