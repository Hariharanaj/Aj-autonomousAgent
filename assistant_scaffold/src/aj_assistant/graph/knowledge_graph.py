"""
Knowledge Graph — Qdrant-backed (Neo4j removed)

This module replaces the old graph/knowledge_graph.py + neo4j_store.py pair.
The "graph" is now represented purely as Qdrant points with relationship
data stored in payload fields.

WHAT HAPPENED TO:
  Neo4j IMPORTS edges  → payload field "imports": ["doc:foo.py"]
  Neo4j RELATED_TO     → payload field "related_to": ["concept:xyz"]
  Neo4j DEFINES        → payload field "defines": ["sym:path::name"]
  Neo4j DISCUSSED_IN   → payload field "session_id": "session_abc"
  GraphSAGE embeddings → Qdrant dense vector search (same semantic result)
  BM25 node fallback   → Qdrant sparse vector search

PUBLIC API IS IDENTICAL to the old KnowledgeGraph — callers don't change.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from aj_assistant.retrieval.qdrant_store import QdrantMemoryStore, QdrantResult
from qdrant_client.models import Filter, FieldCondition, MatchValue


class KnowledgeGraph:
    """
    Document Intelligence Graph — Qdrant-backed.

    Replaces the Neo4j + NetworkX + GraphSAGE KnowledgeGraph.
    All traversal operations now use Qdrant payload filters and vector search.
    """

    def __init__(self) -> None:
        self._store = QdrantMemoryStore()
        n = self._store.count()
        print(f"  🕸️  Knowledge Graph: backend=qdrant | points={n}")

    # ── Build from Repo Map ───────────────────────────────────────────────────

    def build_from_repo_map(self, repo_map) -> dict:
        """
        Ingest the project repo map into Qdrant.
        Each file and symbol becomes a Qdrant point with relationship payloads.
        """
        files = repo_map._get_files()
        if not files:
            return {"files": 0, "symbols": 0, "edges": 0}

        # Build import name → file_path lookup
        from pathlib import Path
        stem_to_path: Dict[str, str] = {
            Path(fi.rel_path).stem.lower(): fi.rel_path for fi in files
        }

        chunks = []
        for fi in files:
            doc_id = f"doc:{fi.rel_path}"

            # Resolve IMPORTS edges
            import_ids = [
                f"doc:{stem_to_path[imp.lower()]}"
                for imp in fi.imports
                if imp.lower() in stem_to_path and stem_to_path[imp.lower()] != fi.rel_path
            ]

            # Symbol node IDs
            define_ids = [f"sym:{fi.rel_path}::{sym.name}" for sym in fi.symbols]

            # Document chunk
            chunks.append({
                "chunk_id":   doc_id,
                "file_path":  fi.rel_path,
                "start_line": 0,
                "end_line":   0,
                "language":   fi.ext.lstrip("."),
                "node_type":  "file",
                "labels":     ["Document"],
                "text":       fi.rel_path + " " + " ".join(s.name for s in fi.symbols[:10]),
                "raw_text":   fi.rel_path,
                "hub":        fi.is_hub(),
                "imports":    import_ids,
                "defines":    define_ids,
                "related_to": [],
                "session_id": "",
                "category":   "",
                "confidence": 1.0,
            })

            # Symbol chunks
            for sym in fi.symbols:
                sym_id = f"sym:{fi.rel_path}::{sym.name}"
                tokens = _tokenize_name(sym.name)
                related = [f"concept:{re.sub(r'[^a-z0-9]', '_', t.lower())[:40]}"
                           for t in tokens if len(t) >= 4]
                chunks.append({
                    "chunk_id":   sym_id,
                    "file_path":  fi.rel_path,
                    "start_line": 0,
                    "end_line":   0,
                    "language":   fi.ext.lstrip("."),
                    "node_type":  sym.kind,
                    "labels":     ["Symbol"],
                    "text":       f"{sym.kind} {sym.name}({sym.args})",
                    "raw_text":   f"{sym.kind} {sym.name}",
                    "hub":        False,
                    "imports":    [],
                    "defines":    [],
                    "related_to": related,
                    "session_id": "",
                    "category":   "code_concept",
                    "confidence": 1.0,
                })

        upserted = self._store.upsert(chunks)
        return {
            "files":   len(files),
            "symbols": sum(len(f.symbols) for f in files),
            "nodes":   upserted,
            "edges":   sum(len(c.get("imports", [])) + len(c.get("defines", [])) for c in chunks),
        }

    def ingest_semantic_facts(self, semantic_memory) -> int:
        """Ingest L3 semantic memory facts as Fact points in Qdrant."""
        facts = []
        for category in ("preference", "rule", "fact", "project"):
            facts.extend(semantic_memory.all_by_category(category))

        chunks = []
        for f in facts:
            fid = f"fact:{f['key']}"
            tokens = _tokenize_name(f["key"])
            related = [f"concept:{re.sub(r'[^a-z0-9]', '_', t.lower())[:40]}"
                       for t in tokens if len(t) >= 4]
            chunks.append({
                "chunk_id":   fid,
                "file_path":  "",
                "start_line": 0,
                "end_line":   0,
                "language":   "",
                "node_type":  "fact",
                "labels":     ["Fact"],
                "text":       f"{f['key']}: {f['value']}",
                "raw_text":   f"{f['key']}: {f['value']}",
                "hub":        False,
                "imports":    [],
                "defines":    [],
                "related_to": related,
                "session_id": "",
                "category":   f.get("category", "fact"),
                "confidence": float(f.get("confidence", 1.0)),
            })

        if chunks:
            self._store.upsert(chunks)
        return len(facts)

    def ingest_session(self, session_id: str, topic: str, outcome: str = "unknown") -> None:
        """Add a conversation session as a Qdrant point with session_id payload."""
        sid = f"session:{session_id}"
        self._store.upsert([{
            "chunk_id":   sid,
            "file_path":  "",
            "start_line": 0,
            "end_line":   0,
            "language":   "",
            "node_type":  "session",
            "labels":     ["Session"],
            "text":       f"Session {session_id}: {topic} ({outcome})",
            "raw_text":   topic,
            "hub":        False,
            "imports":    [],
            "defines":    [],
            "related_to": [],
            "session_id": session_id,
            "category":   outcome,
            "confidence": 1.0,
        }])

    # ── Training (no-op — Qdrant handles indexing) ────────────────────────────

    def train_embeddings(self) -> dict:
        """No-op. Qdrant builds its own HNSW index automatically on upsert."""
        return {"status": "qdrant_native", "nodes": self._store.count()}

    # ── Query API ─────────────────────────────────────────────────────────────

    def query_similar_nodes(self, query: str, top_k: int = 8,
                            mode: str = "combined") -> List[Tuple[str, float]]:
        """Semantic similarity search — replaces GraphSAGE nearest_nodes()."""
        results = self._store.search_hybrid(query, top_k=top_k)
        return [(r.chunk_id, r.score) for r in results]

    def traverse(self, start_node: str, max_depth: int = 2) -> Dict:
        """
        Simulated multi-hop traversal using payload relationship fields.
        Replaces Neo4j MATCH (a)-[*1..N]-(b) traversal.
        """
        discovered = {start_node: []}
        frontier = [start_node]

        for _ in range(max_depth):
            next_frontier = []
            for node_id in frontier:
                # Look up neighbors via payload scroll (filter by related_to, imports)
                neighbors = (
                    self._store.filter_related(node_id, top_k=8) +
                    self._store.filter_imports(node_id, top_k=8)
                )
                for nbr in neighbors:
                    nid = nbr.chunk_id
                    if nid and nid not in discovered:
                        discovered[nid] = [node_id]
                        next_frontier.append(nid)
            frontier = next_frontier
            if not frontier:
                break

        return {
            "root": start_node,
            "depth": max_depth,
            "nodes_found": len(discovered),
            "paths": discovered,
        }

    def find_hidden_connections(self, query_a: str, query_b: str) -> List[str]:
        """Find nodes bridging two query concepts via shared neighbors."""
        nodes_a = {r.chunk_id for r in self._store.search_hybrid(query_a, top_k=5)}
        nodes_b = {r.chunk_id for r in self._store.search_hybrid(query_b, top_k=5)}
        shared  = nodes_a & nodes_b
        return list(shared)[:6]

    def structural_peers(self, node_id: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Find nodes with similar embedding (same structural role)."""
        results = self._store.search_hybrid(node_id, top_k=top_k + 1)
        return [(r.chunk_id, r.score) for r in results if r.chunk_id != node_id][:top_k]

    # ── Prompt Injection ──────────────────────────────────────────────────────

    def format_for_prompt(self, query: str) -> str:
        """Build a KG context block for LLM prompt injection."""
        if self._store.count() == 0:
            return ""

        lines = ["### 🕸️ Knowledge Graph Context:"]

        similar = self.query_similar_nodes(query, top_k=5)
        if similar:
            lines.append("**Relevant graph nodes** (Qdrant hybrid search):")
            for node_id, score in similar:
                parts = node_id.split(":", 1)
                label = parts[-1] if len(parts) > 1 else node_id
                lines.append(f"  • {label} (sim={score:.3f})")

        words = [w for w in query.split() if len(w) > 4]
        if len(words) >= 2:
            path = self.find_hidden_connections(words[0], words[-1])
            if path:
                chain = " ↔ ".join(p.split(":")[-1] for p in path[:4])
                lines.append(f"**Shared context**: `{words[0]}` ↔ `{words[-1]}`")
                lines.append(f"  Nodes: {chain}")

        return "\n".join(lines) + "\n" if len(lines) > 1 else ""

    # ── Status ────────────────────────────────────────────────────────────────

    @property
    def is_built(self) -> bool:
        return self._store.count() > 0

    def status(self) -> dict:
        return {
            "backend": "qdrant",
            "nodes":   self._store.count(),
            "edges":   "stored_as_payload",
        }


# ── Name tokenizer ────────────────────────────────────────────────────────────

def _tokenize_name(name: str) -> List[str]:
    parts = name.split("_")
    tokens = []
    for part in parts:
        camel_parts = re.sub(r"([A-Z])", r" \1", part).split()
        tokens.extend(t.lower() for t in camel_parts if t)
    return [t for t in tokens if len(t) >= 3]
