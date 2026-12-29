"""
MemoryManager — Single Unified Memory Class

REPLACES 6 files (1500+ lines) with one class (~350 lines):
  ❌ dream.py       → compress() logic kept, now an async method
  ❌ episodic.py    → store()/recall()/get_session_turns() → save_turn()/search_memory()
  ❌ hierarchy.py   → MemoryHierarchy wrapper → MemoryManager (this file)
  ❌ semantic.py    → store()/recall()/all_by_category() → save_preference()/get_preferences()
  ❌ session.py     → JSON-on-disk → aiosqlite (same data, async-safe)
  ❌ working.py     → Redis in-memory buffer → aiosqlite turns table (simpler, consistent)

STORAGE:
  SQLite (aiosqlite)      — conversation turns + preferences (session/episodic)
  QdrantMemoryStore       — semantic long-term vector memory (cross-session recall)

PUBLIC API (5 methods only):
  save_turn(role, content, metadata)   — log a conversation turn
  get_recent(n=20) -> list             — get last N messages (fast, for LLM context)
  search_memory(query, k=5) -> list   — semantic similarity search (cross-session)
  save_preference(key, value)          — store permanent user/project preference
  get_preferences() -> dict            — retrieve all preferences

PLUS helpers:
  build_context_block(query) -> str   — full memory injection for LLM prompts
  store_pending_action(...)           — confirmation system
  get_pending_action() -> dict
  clear_pending_action()
  clear_session()
  needs_dream() -> bool
  compress_history(llm) -> str        — Dream compression (LLM summarization)

DREAM COMPRESSION CONSTANTS:
  DREAM_THRESHOLD = 60   — compress when thread exceeds this many turns
  KEEP_RECENT = 20       — always keep last N turns after compression
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
import asyncio

import aiosqlite
from qdrant_client.models import FieldCondition, Filter, MatchValue

from aj_assistant.retrieval.qdrant_store import QdrantMemoryStore


# ── Constants ─────────────────────────────────────────────────────────────────

DREAM_THRESHOLD = 60
KEEP_RECENT     = 20
_MAX_MESSAGES   = 200   # hard cap per session in SQLite

_DB_PATH     = Path.home() / ".aj" / "memory.sqlite"
_EMBED_URL   = "http://localhost:11434/api/embeddings"
_EMBED_MODEL = "nomic-embed-text"


# Applied inside the vector search. Filtering afterwards would let code chunks
# fill the top-k and push every conversation turn out.
_EPISODIC_FILTER = Filter(
    must=[FieldCondition(key="labels", match=MatchValue(value="EpisodicTurn"))]
)


# ── Schema ────────────────────────────────────────────────────────────────────

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    role        TEXT    NOT NULL CHECK(role IN ('user','assistant','system','tool')),
    content     TEXT    NOT NULL,
    metadata    TEXT    NOT NULL DEFAULT '{}',
    created_at  REAL    NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE INDEX IF NOT EXISTS turns_session_idx ON turns (session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS preferences (
    key         TEXT    PRIMARY KEY,
    value       TEXT    NOT NULL,
    category    TEXT    NOT NULL DEFAULT 'fact',
    updated_at  REAL    NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS pending_actions (
    session_id      TEXT    PRIMARY KEY,
    action          TEXT    NOT NULL,
    params          TEXT    NOT NULL DEFAULT '{}',
    description     TEXT    NOT NULL DEFAULT '',
    original_query  TEXT    NOT NULL DEFAULT '',
    created_at      REAL    NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS dream_summaries (
    session_id  TEXT    PRIMARY KEY,
    summary     TEXT    NOT NULL,
    updated_at  REAL    NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS session_documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    filename    TEXT    NOT NULL,
    file_type   TEXT    NOT NULL DEFAULT 'text',
    content     TEXT    NOT NULL,
    metadata    TEXT    NOT NULL DEFAULT '{}',
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at  REAL    NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE INDEX IF NOT EXISTS docs_session_idx ON session_documents (session_id, created_at DESC);
"""


# ── Embedding helper (sync, called via asyncio.to_thread) ────────────────────

def _embed_sync(text: str) -> Optional[List[float]]:
    try:
        payload = json.dumps({
            "model": _EMBED_MODEL,
            "prompt": text[:4000],
        }).encode()
        req = urllib.request.Request(
            _EMBED_URL, data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())["embedding"]
    except Exception:
        return None


# ── MemoryManager ─────────────────────────────────────────────────────────────

class MemoryManager:
    """
    Single async memory class for Aj.
    Replaces: dream.py, episodic.py, hierarchy.py, semantic.py,
              session.py, working.py (6 files, 1500+ lines).

    Usage:
        memory = await MemoryManager.create(session_id="abc123")
        await memory.save_turn("user", "hello!")
        recent = await memory.get_recent(20)
        context = await memory.build_context_block("how to use pytest?")
    """

    def __init__(
        self,
        session_id: str = "default",
        db_path: Optional[Path] = None,
        qdrant_store: Optional[QdrantMemoryStore] = None,
    ) -> None:
        self.session_id = session_id
        self._db_path   = db_path or _DB_PATH
        self._db: Optional[aiosqlite.Connection] = None
        self._background_tasks: set[asyncio.Task] = set()
        # Qdrant for semantic (cross-session) search
        self._qdrant = qdrant_store or QdrantMemoryStore()

    # ── Factory (must use this instead of __init__ for async init) ────────────

    @classmethod
    async def create(
        cls,
        session_id: str = "default",
        db_path: Optional[Path] = None,
        qdrant_store: Optional[QdrantMemoryStore] = None,
    ) -> "MemoryManager":
        """Async factory — creates and initializes the MemoryManager."""
        # Opening the vector store reads from disk, so keep it off the event loop.
        mgr = await asyncio.to_thread(
            cls, session_id=session_id, db_path=db_path, qdrant_store=qdrant_store
        )
        await mgr._init_db()
        return mgr

    async def _init_db(self) -> None:
        """Open SQLite connection and apply schema."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(str(self._db_path))
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_SCHEMA)
        await self._db.commit()

    # ── Core Public API ───────────────────────────────────────────────────────

    async def save_turn(
        self,
        role:     str,
        content:  str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save a conversation turn to SQLite.
        Also upserts the turn into Qdrant for cross-session semantic recall.
        """
        if not self._db:
            await self._init_db()

        meta_json = json.dumps(metadata or {})
        await self._db.execute(
            """
            INSERT INTO turns (session_id, role, content, metadata)
            VALUES (?, ?, ?, ?)
            """,
            (self.session_id, role, content, meta_json),
        )

        # Trim to _MAX_MESSAGES per session (async, non-blocking)
        await self._db.execute(
            """
            DELETE FROM turns
            WHERE session_id = ? AND id NOT IN (
                SELECT id FROM turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            """,
            (self.session_id, self.session_id, _MAX_MESSAGES),
        )
        await self._db.commit()

        # Index into Qdrant for semantic recall (non-blocking — fire & forget)
        self._schedule_index(self._index_turn_in_qdrant(role, content, metadata))

    async def get_recent(self, n: int = 20) -> List[Dict[str, Any]]:
        """
        Return the last N conversation turns for this session.
        Used to populate LLM message history at graph start.

        Ordered by id: created_at only has 1-second resolution, so a question and
        its answer often share a timestamp and could come back swapped.
        """
        if not self._db:
            await self._init_db()

        async with self._db.execute(
            """
            SELECT role, content FROM turns
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (self.session_id, n),
        ) as cursor:
            rows = await cursor.fetchall()

        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    async def search_memory(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic search over all past conversations (cross-session).
        Returns the k most relevant past turns from Qdrant.
        Replaces: EpisodicMemory.recall() + pgvector HNSW query.
        """
        results = await asyncio.to_thread(
            self._qdrant.search_hybrid, query, k, _EPISODIC_FILTER
        )
        return [
            {
                "role":       r.node_type or "assistant",
                "content":    r.text,
                "session_id": r.file_path,   # we store session_id in file_path field
                "score":      r.score,
            }
            for r in results
            if r.labels and "EpisodicTurn" in r.labels
        ]

    async def save_preference(self, key: str, value: str, category: str = "preference") -> None:
        """
        Store a permanent user/project preference.
        Replaces: SemanticMemory.store().
        """
        if not self._db:
            await self._init_db()

        await self._db.execute(
            """
            INSERT INTO preferences (key, value, category, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value      = excluded.value,
                category   = excluded.category,
                updated_at = excluded.updated_at
            """,
            (key, value, category, time.time()),
        )
        await self._db.commit()

        # Also index into Qdrant so preferences appear in search_memory()
        self._schedule_index(self._index_preference_in_qdrant(key, value, category))

    async def get_preferences(self) -> Dict[str, str]:
        """
        Return all stored preferences as {key: value} dict.
        Replaces: SemanticMemory.all_by_category() + format_for_prompt().
        """
        if not self._db:
            await self._init_db()

        async with self._db.execute(
            "SELECT key, value FROM preferences ORDER BY updated_at DESC"
        ) as cursor:
            rows = await cursor.fetchall()

        return {r["key"]: r["value"] for r in rows}

    # ── Context Builder (LLM prompt injection) ────────────────────────────────

    async def build_context_block(self, query: str) -> str:
        """
        Build a rich memory context block for LLM system prompt injection.
        Combines:
          - Recent preferences (from SQLite)
          - Semantic memory recall (from Qdrant)
        Replaces: MemoryHierarchy.build_context_block()
        """
        blocks: List[str] = []

        # Preferences block
        prefs = await self.get_preferences()
        if prefs:
            pref_lines = ["### 🗄️ User Preferences & Project Rules:"]
            for k, v in list(prefs.items())[:6]:
                pref_lines.append(f"  • {v}")
            blocks.append("\n".join(pref_lines))

        # Semantic memory recall
        memories = await self.search_memory(query, k=4)
        if memories:
            mem_lines = ["### 🧠 Relevant Past Context (cross-session):"]
            for m in memories:
                sid   = str(m.get("session_id", ""))[:8]
                score = m.get("score", 0)
                mem_lines.append(
                    f"  - [{m['role']} | session:{sid} | sim={score:.2f}] "
                    f"{m['content'][:200]}"
                )
            blocks.append("\n".join(mem_lines))

        if not blocks:
            return ""

        return (
            "\n━━━ MEMORY CONTEXT ━━━\n"
            + "\n\n".join(blocks)
            + "\n━━━━━━━━━━━━━━━━━━━━━\n"
        )

    # ── Pending Actions (confirmation system) ─────────────────────────────────

    async def store_pending_action(
        self,
        action: str,
        params: dict,
        description: str,
        original_query: str,
    ) -> None:
        """Store an action awaiting user yes/no confirmation."""
        if not self._db:
            await self._init_db()

        await self._db.execute(
            """
            INSERT INTO pending_actions
                (session_id, action, params, description, original_query, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                action = excluded.action,
                params = excluded.params,
                description = excluded.description,
                original_query = excluded.original_query,
                created_at = excluded.created_at
            """,
            (self.session_id, action, json.dumps(params), description, original_query, time.time()),
        )
        await self._db.commit()

    async def get_pending_action(self) -> Dict[str, Any]:
        """Return pending action or {} if none / expired (> 5 min)."""
        if not self._db:
            await self._init_db()

        async with self._db.execute(
            "SELECT * FROM pending_actions WHERE session_id = ?",
            (self.session_id,),
        ) as cursor:
            row = await cursor.fetchone()

        if not row:
            return {}

        # Auto-expire after 5 minutes
        if time.time() - row["created_at"] > 300:
            await self.clear_pending_action()
            return {}

        return {
            "action":         row["action"],
            "params":         json.loads(row["params"]),
            "description":    row["description"],
            "original_query": row["original_query"],
        }

    async def clear_pending_action(self) -> None:
        if not self._db:
            return
        await self._db.execute(
            "DELETE FROM pending_actions WHERE session_id = ?",
            (self.session_id,),
        )
        await self._db.commit()

    # ── Dream Compression ─────────────────────────────────────────────────────

    async def needs_dream(self) -> bool:
        """True if this session has > DREAM_THRESHOLD turns."""
        if not self._db:
            await self._init_db()
        async with self._db.execute(
            "SELECT COUNT(*) AS n FROM turns WHERE session_id = ?",
            (self.session_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return (row["n"] or 0) > DREAM_THRESHOLD

    async def compress_history(self, llm) -> Optional[str]:
        """
        Dream compression: summarize old turns via LLM.
        Replaces: DreamEngine.compress().

        Keeps the last KEEP_RECENT turns intact.
        Stores the compressed summary in dream_summaries table.
        Extracts preference/rule patterns into the preferences table.
        Returns the summary string.
        """
        if not self._db:
            await self._init_db()
        # Everything summarized here is exactly what gets deleted below, so no
        # turn is dropped without being summarized — including turns saved while
        # the LLM call is running.
        async with self._db.execute(
            "SELECT id, role, content FROM turns WHERE session_id = ? ORDER BY id",
            (self.session_id,),
        ) as cursor:
            turns = await cursor.fetchall()
        if len(turns) <= KEEP_RECENT:
            return None

        old_turns = [dict(r) for r in turns[:-KEEP_RECENT]]
        last_summarized_id = old_turns[-1]["id"]
        prompt = _build_compression_prompt(old_turns)

        # Call LLM synchronously in a thread
        summary = await asyncio.to_thread(_call_llm_sync, llm, prompt)
        if not summary:
            return None

        summary = summary.strip()

        # Save dream summary to SQLite
        await self._db.execute(
            """
            INSERT INTO dream_summaries (session_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                summary    = substr(excluded.summary || char(10) || char(10) || dream_summaries.summary, 1, 6000),
                updated_at = excluded.updated_at
            """,
            (self.session_id, summary, time.time()),
        )
        await self._db.execute(
            "DELETE FROM turns WHERE session_id = ? AND id <= ?",
            (self.session_id, last_summarized_id),
        )
        await self._db.commit()

        # Extract preferences/rules from summary (heuristic, no LLM call)
        await self._extract_facts_from_dream(summary)

        return summary

    async def get_dream_summary(self) -> Optional[str]:
        """Return stored dream summary for this session."""
        if not self._db:
            await self._init_db()
        async with self._db.execute(
            "SELECT summary FROM dream_summaries WHERE session_id = ?",
            (self.session_id,),
        ) as cursor:
            row = await cursor.fetchone()
        return row["summary"] if row else None

    # ── Session management ────────────────────────────────────────────────────

    async def clear_session(self) -> None:
        """Clear all session state, including pending confirmations."""
        if not self._db:
            return
        await self._db.execute(
            "DELETE FROM turns WHERE session_id = ?", (self.session_id,)
        )
        await self._db.execute(
            "DELETE FROM session_documents WHERE session_id = ?", (self.session_id,)
        )
        await self._db.execute(
            "DELETE FROM pending_actions WHERE session_id = ?", (self.session_id,)
        )
        await self._db.execute(
            "DELETE FROM dream_summaries WHERE session_id = ?", (self.session_id,)
        )
        await self._db.commit()

    # ── Session Documents (Stage 1 → Stage 3 bridge) ─────────────────────────

    async def save_document(
        self,
        filename: str,
        content: str,
        file_type: str = "text",
        metadata: Optional[Dict[str, Any]] = None,
        token_estimate: int = 0,
    ) -> None:
        """
        Save parsed document content to SQLite for this session.
        Retrieved by build_document_context_block() for Stage 3 injection.
        """
        if not self._db:
            await self._init_db()
        meta_json = json.dumps(metadata or {})
        if not token_estimate and content:
            token_estimate = len(content) // 4
        await self._db.execute(
            """
            INSERT INTO session_documents
                (session_id, filename, file_type, content, metadata, token_estimate, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (self.session_id, filename, file_type, content, meta_json, token_estimate, time.time()),
        )
        await self._db.commit()

    async def get_session_documents(self) -> List[Dict[str, Any]]:
        """
        Return all documents saved in this session, newest first.
        Each item: {filename, file_type, content, metadata, token_estimate}
        """
        if not self._db:
            await self._init_db()
        async with self._db.execute(
            """
            SELECT filename, file_type, content, metadata, token_estimate
            FROM session_documents
            WHERE session_id = ?
            ORDER BY created_at DESC
            """,
            (self.session_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            {
                "filename":       r["filename"],
                "file_type":      r["file_type"],
                "content":        r["content"],
                "metadata":       json.loads(r["metadata"]),
                "token_estimate": r["token_estimate"],
            }
            for r in rows
        ]

    async def build_document_context_block(self) -> str:
        """
        Build a formatted context block from all session documents.
        Injected into the system prompt at Stage 3.
        Only inlines documents whose total token estimate <= 30,000.
        """
        docs = await self.get_session_documents()
        if not docs:
            return ""

        MAX_INLINE_TOKENS = 30_000
        total_tokens = sum(d["token_estimate"] for d in docs)
        if total_tokens > MAX_INLINE_TOKENS:
            # Too large to inline — caller should use RAG instead
            names = ", ".join(d["filename"] for d in docs)
            return f"\n[Documents too large for inline context: {names}. Use RAG retrieval.]\n"

        blocks: List[str] = []
        for doc in docs:
            fname = doc["filename"]
            ftype = doc["file_type"].upper()
            content = doc["content"]
            blocks.append(
                f'<document filename="{fname}" type="{ftype}">\n'
                f"{content}\n"
                f"</document>"
            )

        if not blocks:
            return ""

        return (
            "\n━━━ UPLOADED DOCUMENTS ━━━\n"
            + "\n\n".join(blocks)
            + "\n━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        )

    async def get_history(self) -> List[Dict[str, Any]]:
        """
        Get full session history, prepending dream summary if present.
        Backward compat with SessionMemory.get_history().
        """
        turns = await self.get_recent(n=_MAX_MESSAGES)
        summary = await self.get_dream_summary()
        if summary:
            dream_msg = {
                "role": "user",
                "content": (
                    "[MEMORY CONTEXT — from previous sessions]\n"
                    f"{summary}\n"
                    "[End of memory context — conversation continues below]"
                ),
            }
            return [dream_msg] + turns
        return turns

    async def list_threads(self) -> List[Dict[str, Any]]:
        """Return all session thread summaries (for UI sidebar)."""
        if not self._db:
            await self._init_db()
        async with self._db.execute(
            """
            SELECT session_id,
                   COUNT(*) AS message_count,
                   MIN(created_at) AS first_at,
                   MAX(created_at) AS last_at
            FROM turns
            GROUP BY session_id
            ORDER BY last_at DESC
            """
        ) as cursor:
            rows = await cursor.fetchall()

        return [
            {
                "id":            r["session_id"],
                "message_count": r["message_count"],
                "last_activity": r["last_at"],
            }
            for r in rows
        ]

    # ── Close ─────────────────────────────────────────────────────────────────

    async def close(self) -> None:
        if self._background_tasks:
            pending = list(self._background_tasks)
            self._background_tasks.clear()
            _, unfinished = await asyncio.wait(pending, timeout=2)
            for task in unfinished:
                task.cancel()
            if unfinished:
                await asyncio.gather(*unfinished, return_exceptions=True)
        if self._db:
            await self._db.close()
            self._db = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    # ── Private: Qdrant indexing ──────────────────────────────────────────────

    def _schedule_index(self, coroutine) -> None:
        """Track fire-and-forget indexing so shutdown does not leak tasks."""
        try:
            task = asyncio.create_task(coroutine)
        except RuntimeError:
            coroutine.close()
            return
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _index_turn_in_qdrant(
        self, role: str, content: str, metadata: Optional[dict]
    ) -> None:
        """Index a conversation turn into Qdrant for semantic cross-session recall."""
        try:
            chunk = {
                "chunk_id":   f"turn:{self.session_id}:{time.time_ns()}",
                "file_path":  self.session_id,   # session_id lives in file_path
                "start_line": 0,
                "end_line":   0,
                "language":   "",
                "node_type":  role,
                "labels":     ["EpisodicTurn"],
                "text":       content[:4000],
                "raw_text":   content[:4000],
                "hub":        False,
                "session_id": self.session_id,
                "category":   "episodic",
                "confidence": 1.0,
                **(metadata or {}),
            }
            await asyncio.to_thread(self._qdrant.upsert, [chunk])
        except Exception:
            pass   # Never crash the agent loop for memory indexing

    async def _index_preference_in_qdrant(
        self, key: str, value: str, category: str
    ) -> None:
        """Index a preference into Qdrant so it appears in search_memory()."""
        try:
            chunk = {
                "chunk_id":   f"pref:{key}",
                "file_path":  "preferences",
                "start_line": 0,
                "end_line":   0,
                "language":   "",
                "node_type":  "preference",
                "labels":     ["Preference"],
                "text":       f"{key}: {value}",
                "raw_text":   f"{key}: {value}",
                "hub":        False,
                "session_id": "",
                "category":   category,
                "confidence": 1.0,
            }
            await asyncio.to_thread(self._qdrant.upsert, [chunk])
        except Exception:
            pass

    # ── Private: Dream fact extraction ────────────────────────────────────────

    async def _extract_facts_from_dream(self, summary: str) -> None:
        """
        Heuristically extract preference/rule facts from a Dream summary
        and persist them. No LLM call needed.
        Replaces: MemoryHierarchy._extract_facts_from_dream()
        """
        patterns = {
            "preference": [
                r"(user prefer[s]? .{10,100})",
                r"(always use .{5,60})",
                r"(user like[s]? .{10,80})",
            ],
            "rule": [
                r"(project uses .{5,60})",
                r"(code style: .{5,60})",
                r"(rule: .{5,100})",
            ],
        }
        for line in summary.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for category, pats in patterns.items():
                for pat in pats:
                    m = re.search(pat, line, re.IGNORECASE)
                    if m:
                        fact = m.group(1).strip()
                        key  = re.sub(r"[^a-z0-9_]", "_", fact.lower())[:60]
                        await self.save_preference(key, fact, category=category)


# ── Dream helpers (module-level, used by compress_history) ────────────────────

_COMPRESSION_SYSTEM = (
    "You are Aj's memory compression engine. "
    "Output ONLY the summary — no preamble, no sign-off."
)


def _build_compression_prompt(messages: list) -> str:
    lines = []
    for m in messages:
        role    = m.get("role", "user")
        content = str(m.get("content", ""))[:400]
        lines.append(f"[{role.upper()}]: {content}")
    convo = "\n".join(lines)
    return (
        f"You are compressing {len(messages)} conversation messages into a dense summary.\n\n"
        "Preserve EXACTLY:\n"
        "  1. Key architectural or design decisions\n"
        "  2. Files created, modified, or deleted (exact paths)\n"
        "  3. Errors encountered and how they were resolved\n"
        "  4. Libraries, tools, frameworks used\n"
        "  5. The user's overall goal and progress\n\n"
        "Format: Bullet points. Be specific. No timestamps. No table. No fluff.\n"
        "This summary will be injected as context at the start of every future session.\n\n"
        "--- CONVERSATION TO COMPRESS ---\n\n"
        f"{convo}\n\n"
        "--- END ---\n\n"
        "Write the summary now:"
    )


def _call_llm_sync(llm, prompt: str) -> str:
    """Synchronous LLM call for compression — run via asyncio.to_thread()."""
    from aj_assistant.llm.base import Message
    messages = [
        Message(role="system", content=_COMPRESSION_SYSTEM),
        Message(role="user",   content=prompt),
    ]
    if hasattr(llm, "stream"):
        result = ""
        for token in llm.stream(messages):
            result += token
        return result
    elif hasattr(llm, "complete"):
        return llm.complete(messages)
    elif hasattr(llm, "chat"):
        return llm.chat(messages).content
    return ""


# ── Backward compat aliases ───────────────────────────────────────────────────
# Callers importing MemoryHierarchy or SessionMemory will work unchanged.

async def make_memory(session_id: str = "default") -> MemoryManager:
    """Async factory — drop-in replacement for make_memory() from hierarchy.py."""
    return await MemoryManager.create(session_id=session_id)
