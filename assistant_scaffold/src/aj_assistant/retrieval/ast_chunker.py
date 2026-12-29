"""
AST Chunker — Phase 2: Smart Code Chunking via Tree-sitter

PROBLEM WITH OLD APPROACH (indexer.py line 131):
  - Code was split every 60 lines blindly.
  - A class signature could end up in Chunk A, its method body in Chunk B.
  - The LLM lost the context of what class/module the code belonged to.

THIS SOLUTION:
  - Uses Tree-sitter to parse each source file into an Abstract Syntax Tree.
  - Chunks ONLY at meaningful boundaries: class_definition, function_definition,
    decorated_definition, interface_declaration (TypeScript), etc.
  - Prepends a "contextual header" to each chunk so the LLM always knows
    WHICH FILE and WHICH CLASS the code snippet came from.
  - Falls back to line-based chunking for files without parseable syntax
    (e.g. YAML, Markdown, plain text).

Supported languages: Python, JavaScript, TypeScript (TSX/JSX).
Fallback (line-based): YAML, TOML, JSON, Markdown, HTML, CSS.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# ── Tree-sitter language registry ─────────────────────────────────────────────

def _load_parsers() -> dict:
    """Lazy-load tree-sitter parsers. Returns empty dict on failure."""
    parsers = {}
    try:
        import tree_sitter_python as tsp
        from tree_sitter import Language, Parser
        py_lang = Language(tsp.language())
        p = Parser(py_lang)
        parsers["py"] = p
    except Exception:
        pass

    try:
        import tree_sitter_javascript as tsj
        from tree_sitter import Language, Parser
        js_lang = Language(tsj.language())
        p = Parser(js_lang)
        parsers["js"]  = p
        parsers["jsx"] = p
    except Exception:
        pass

    try:
        import tree_sitter_typescript as tst
        from tree_sitter import Language, Parser
        ts_lang = Language(tst.language_typescript())
        tsx_lang = Language(tst.language_tsx())
        parsers["ts"]  = Parser(ts_lang)
        parsers["tsx"] = Parser(tsx_lang)
    except Exception:
        pass

    return parsers


_PARSERS: dict = {}   # populated lazily on first use


# ── AST node types to chunk at ─────────────────────────────────────────────────

_CHUNK_NODE_TYPES = {
    # Python
    "function_definition",
    "async_function_definition",
    "class_definition",
    "decorated_definition",
    # JavaScript / TypeScript
    "function_declaration",
    "arrow_function",
    "class_declaration",
    "method_definition",
    "export_statement",
    "interface_declaration",
    "type_alias_declaration",
    "lexical_declaration",      # const/let at module level
}

# Minimum characters for a chunk to be worth indexing
_MIN_CHUNK_CHARS = 40

# Max chars per chunk (avoid flooding the embedding model)
_MAX_CHUNK_CHARS = 4000

# Lines of overlap for fallback line-based chunking
_CHUNK_LINES = 60
_OVERLAP     = 10


# ── Data models ────────────────────────────────────────────────────────────────

@dataclass
class ASTChunk:
    """A single logical code unit ready for embedding."""
    text: str              # The actual code (with contextual header)
    raw_text: str          # The code without the header (for BM25 indexing)
    file_path: str
    start_line: int
    end_line: int
    language: str
    node_type: str         # e.g. "function_definition", "class_definition"
    chunk_id: str = field(default="")

    def __post_init__(self):
        if not self.chunk_id:
            raw = f"{self.file_path}:{self.start_line}:{self.end_line}"
            self.chunk_id = hashlib.md5(raw.encode()).hexdigest()[:12]


# ── Header builder ─────────────────────────────────────────────────────────────

def _build_header(file_path: str, node_type: str, start_line: int) -> str:
    """
    Build a contextual header prepended to every chunk.
    This tells the embedding model AND the LLM exactly where this code lives.

    Example output:
      # File: src/aj_assistant/agent/orchestrator.py | Type: class_definition | Line: 49
    """
    rel = file_path
    try:
        rel = str(Path(file_path).relative_to(Path.cwd()))
    except ValueError:
        pass
    return f"# File: {rel} | Type: {node_type} | Line: {start_line}\n"


# ── AST walker ─────────────────────────────────────────────────────────────────

def _walk_ast(node, source_bytes: bytes, file_path: str,
              language: str, chunks: list[ASTChunk]) -> None:
    """
    Recursively walk the AST tree and collect chunks at meaningful boundaries.
    """
    if node.type in _CHUNK_NODE_TYPES:
        raw_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

        # Skip tiny stubs — they add noise to the index
        if len(raw_text) < _MIN_CHUNK_CHARS:
            return

        # Truncate oversized chunks
        oversized = len(raw_text) > _MAX_CHUNK_CHARS
        if oversized:
            raw_text = raw_text[:_MAX_CHUNK_CHARS] + "\n# ... (truncated)"

        start_line = node.start_point[0] + 1
        end_line   = node.end_point[0] + 1
        header     = _build_header(file_path, node.type, start_line)
        full_text  = header + raw_text

        chunks.append(ASTChunk(
            text=full_text,
            raw_text=raw_text,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            language=language,
            node_type=node.type,
        ))
        # Don't recurse into children of a chunk — avoid duplicating nested defs.
        # Exceptions: decorated_definition → recurse to get the inner function;
        # oversized nodes → recurse, or methods past the cut are never indexed.
        if node.type != "decorated_definition" and not oversized:
            return

    for child in node.children:
        _walk_ast(child, source_bytes, file_path, language, chunks)


# ── Fallback: line-based chunking ─────────────────────────────────────────────

def _line_based_chunks(source: str, file_path: str, language: str) -> list[ASTChunk]:
    """Fallback for files without a tree-sitter parser (YAML, MD, etc.)."""
    lines  = source.splitlines()
    chunks = []
    i = 0
    while i < len(lines):
        end      = min(i + _CHUNK_LINES, len(lines))
        raw_text = "\n".join(lines[i:end])
        if raw_text.strip() and len(raw_text) >= _MIN_CHUNK_CHARS:
            start_line = i + 1
            end_line   = end
            header     = _build_header(file_path, "text_block", start_line)
            chunks.append(ASTChunk(
                text=header + raw_text,
                raw_text=raw_text,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                language=language,
                node_type="text_block",
            ))
        i += _CHUNK_LINES - _OVERLAP
    return chunks


# ── Public API ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, file_path: str) -> list[ASTChunk]:
    """Chunk already-extracted document text by lines. Short documents are kept."""
    language = Path(file_path).suffix.lstrip(".").lower()
    chunks = _line_based_chunks(text, file_path, language)
    if not chunks and text.strip():
        chunks = [ASTChunk(
            text=_build_header(file_path, "text_block", 1) + text, raw_text=text,
            file_path=file_path, start_line=1, end_line=len(text.splitlines()),
            language=language, node_type="text_block",
        )]
    return chunks


def chunk_file(file_path: str) -> list[ASTChunk]:
    """
    Parse a source file and return a list of ASTChunks.

    - For Python/JS/TS: uses Tree-sitter to chunk at class/function boundaries.
    - For other files: falls back to overlapping line-based chunking.
    """
    global _PARSERS
    if not _PARSERS:
        _PARSERS = _load_parsers()

    path = Path(file_path)
    ext  = path.suffix.lstrip(".").lower()

    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    if not source.strip():
        return []

    # ── AST path ──────────────────────────────────────────────────────────────
    if ext in _PARSERS:
        parser       = _PARSERS[ext]
        source_bytes = source.encode("utf-8")
        try:
            tree   = parser.parse(source_bytes)
            chunks: list[ASTChunk] = []
            _walk_ast(tree.root_node, source_bytes, file_path, ext, chunks)
            if chunks:
                return chunks
            # If AST produced no chunks (e.g. a file of only imports),
            # fall through to line-based
        except Exception:
            pass

    # ── Fallback path ─────────────────────────────────────────────────────────
    return _line_based_chunks(source, file_path, ext)
