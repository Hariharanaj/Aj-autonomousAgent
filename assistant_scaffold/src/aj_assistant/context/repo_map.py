"""
Repo Map — Phase 3: Aider-style Global Codebase Awareness

THE PROBLEM WITHOUT THIS:
  The LLM sees one code chunk at a time (from Qdrant retrieval).
  It has NO idea how the rest of the project is structured.
  It doesn't know: "Where does AgentOrchestrator live?", "What calls graph_loop?",
  "Which files are the most important hubs in this project?"
  → It hallucinates file paths, invents class names, misses dependencies.

THE SOLUTION (Aider-style Repo Map):
  Generate a token-efficient, ranked map of the ENTIRE project and inject it
  at the top of EVERY system prompt. The LLM always knows the full architecture.

  Example output injected into the prompt:
  ┌──────────────────────────────────────────────────────┐
  │ src/aj_assistant/agent/                              │
  │   orchestrator.py  (⭐ hub)                          │
  │     class AgentOrchestrator                         │
  │       __init__(settings, use_full_prompt)            │
  │       stream_handle(query, mode)                    │
  │       _get_llm(mode, query)                         │
  │   graph_loop.py                                     │
  │     class GraphAgentLoop                            │
  │       run(query, history) → str                     │
  │       run_streaming(query, history) → Iterator      │
  │   nodes/                                            │
  │     planner_node.py                                 │
  │       planner_node(state) → dict                    │
  └──────────────────────────────────────────────────────┘

HOW THE RANKING WORKS:
  1. Parse every source file → extract classes, functions, methods, imports
  2. Build a "reference graph": which files import which files
  3. Score files by in-degree (how many other files import them) — "hub" files
  4. If a query is provided, also score files by BM25 similarity to the query
  5. Render the top N files within a strict token budget (default: 2000 tokens)

This is the same core idea as Aider's repo map (by Paul Gauthier), adapted for
local use without requiring the `grep-ast` dependency.
"""

from __future__ import annotations

import ast
import hashlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# ── Config ────────────────────────────────────────────────────────────────────

_SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    "dist", "build", ".mypy_cache", ".eggs", ".pytest_cache",
    ".next", "out", "target",      # Next.js and Rust build output
}

_SUPPORTED_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs"}

# Tokens budget (1 token ≈ 4 chars)
_DEFAULT_TOKEN_BUDGET = 2000
_CHARS_PER_TOKEN      = 4

# Cache TTL in seconds (rebuild the map only when files change)
_CACHE_TTL = 30


# ── Symbol models ─────────────────────────────────────────────────────────────

@dataclass
class Symbol:
    """A class, function, or method extracted from a source file."""
    name:      str
    kind:      str          # "class", "function", "method", "async_function"
    parent:    str = ""     # parent class name (for methods)
    args:      str = ""     # signature snippet (first line only)
    lineno:    int = 0


@dataclass
class FileInfo:
    """Metadata and symbols extracted from a single source file."""
    rel_path:  str
    abs_path:  str
    ext:       str
    symbols:   List[Symbol]   = field(default_factory=list)
    imports:   List[str]      = field(default_factory=list)   # module names imported
    ref_score: float          = 0.0    # how many other files import this one

    def is_hub(self) -> bool:
        return self.ref_score >= 2.0


# ── Python AST symbol extractor ───────────────────────────────────────────────

def _extract_python_symbols(source: str, rel_path: str) -> Tuple[List[Symbol], List[str]]:
    """
    Parse Python source with the stdlib ast module.
    Returns (symbols, imported_module_names).
    """
    symbols: List[Symbol] = []
    imports: List[str]    = []

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError:
        return symbols, imports

    def _sig(args_node) -> str:
        """Render the first few argument names from an ast.arguments node."""
        parts = []
        for a in args_node.args[:4]:
            parts.append(a.arg)
        if len(args_node.args) > 4:
            parts.append("…")
        return ", ".join(parts)

    top_level = set(map(id, tree.body))

    for node in ast.walk(tree):
        # ── Imports ───────────────────────────────────────────────────────────
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            # Files are matched by name, so keep the last component:
            # "aj_assistant.agent.models" refers to models.py.
            if node.module:
                imports.append(node.module.split(".")[-1])
            else:       # from . import x
                imports.extend(alias.name for alias in node.names)

        # ── Top-level classes ─────────────────────────────────────────────────
        elif isinstance(node, ast.ClassDef):
            symbols.append(Symbol(
                name=node.name, kind="class", lineno=node.lineno,
            ))
            # Class methods
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_private = item.name.startswith("__") and item.name != "__init__"
                    if not is_private:
                        symbols.append(Symbol(
                            name=item.name,
                            kind="method",
                            parent=node.name,
                            args=_sig(item.args),
                            lineno=item.lineno,
                        ))

        # ── Top-level functions ───────────────────────────────────────────────
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Skip methods and nested functions (methods are listed under their
            # class above) and private helpers
            if id(node) not in top_level or node.name.startswith("_"):
                continue
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            symbols.append(Symbol(
                name=node.name, kind=kind,
                args=_sig(node.args), lineno=node.lineno,
            ))

    return symbols, list(set(imports))


def _js_module_name(spec: str) -> str:
    """'./lib/api.ts' → 'api', matching how files are looked up (by stem)."""
    return Path(spec).stem


def _extract_js_symbols(source: str) -> Tuple[List[Symbol], List[str]]:
    """
    Lightweight regex-based JS/TS symbol extractor.
    Tree-sitter is available but this keeps Phase 3 import-free for
    the JS case (tree-sitter is used in Phase 2 for chunking).
    """
    import re
    symbols: List[Symbol] = []
    imports: List[str]    = []

    # Imports: import X from 'Y' / require('Y')
    for m in re.finditer(r"from\s+['\"]([^'\"]+)['\"]", source):
        mod = _js_module_name(m.group(1))
        if mod:
            imports.append(mod)
    for m in re.finditer(r"require\(['\"]([^'\"]+)['\"]\)", source):
        mod = _js_module_name(m.group(1))
        if mod:
            imports.append(mod)

    # Classes
    for m in re.finditer(r"^(?:export\s+)?class\s+(\w+)", source, re.MULTILINE):
        symbols.append(Symbol(name=m.group(1), kind="class"))

    # Functions / arrow functions at module level
    for m in re.finditer(
        r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)",
        source, re.MULTILINE
    ):
        symbols.append(Symbol(
            name=m.group(1), kind="function",
            args=m.group(2)[:40],
        ))

    # const/let arrow functions
    for m in re.finditer(
        r"^(?:export\s+)?(?:const|let)\s+(\w+)\s*=\s*(?:async\s+)?\(",
        source, re.MULTILINE
    ):
        symbols.append(Symbol(name=m.group(1), kind="function"))

    return symbols, list(set(imports))


# ── File scanner ──────────────────────────────────────────────────────────────

def _scan_file(abs_path: str, rel_path: str) -> Optional[FileInfo]:
    """Read and parse a single file, returning its FileInfo."""
    path = Path(abs_path)
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    ext = path.suffix.lower()

    if ext == ".py":
        symbols, imports = _extract_python_symbols(source, rel_path)
    elif ext in {".js", ".ts", ".tsx", ".jsx"}:
        symbols, imports = _extract_js_symbols(source)
    else:
        symbols, imports = [], []

    return FileInfo(
        rel_path=rel_path,
        abs_path=abs_path,
        ext=ext,
        symbols=symbols,
        imports=imports,
    )


# ── Reference graph scorer ────────────────────────────────────────────────────

def _score_references(files: List[FileInfo]) -> None:
    """
    Give each file a ref_score = number of other files that import it.
    Higher score → more "hub-like" → rendered with ⭐ marker.
    """
    # Build a simple name → FileInfo map (module names without extension)
    name_map: Dict[str, FileInfo] = {}
    for fi in files:
        stem = Path(fi.rel_path).stem.lower()
        name_map[stem] = fi

    for fi in files:
        for imp in fi.imports:
            target = imp.lower()
            if target in name_map and name_map[target] is not fi:
                name_map[target].ref_score += 1.0


# ── BM25 query ranker ─────────────────────────────────────────────────────────

def _bm25_rank_files(files: List[FileInfo], query: str) -> List[Tuple[float, FileInfo]]:
    """
    Rank files by BM25 similarity to a query string.
    Uses just the file path + symbol names as the document.
    Very fast — no external library needed for this lightweight case.
    """
    import re
    query_tokens = set(re.sub(r"[^a-z0-9]", " ", query.lower()).split())

    scored = []
    for fi in files:
        # Document = file path + all symbol names
        doc = fi.rel_path + " " + " ".join(s.name for s in fi.symbols)
        doc_tokens = set(re.sub(r"[^a-z0-9]", " ", doc.lower()).split())
        overlap = len(query_tokens & doc_tokens)
        # Boost by ref_score (hub files are more important)
        score = overlap + fi.ref_score * 0.5
        scored.append((score, fi))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


# ── Renderer ──────────────────────────────────────────────────────────────────

def _render_tree(
    files: List[FileInfo],
    root:  str,
    token_budget: int,
) -> str:
    """
    Render the repo map as a compact tree within the token budget.
    Files are rendered in the order given (most relevant first), grouped by
    directory, so the budget is spent on the best-ranked files.
    """
    char_budget = token_budget * _CHARS_PER_TOKEN
    lines:  List[str] = []
    used:   int = 0

    # Group files by directory
    dir_map: Dict[str, List[FileInfo]] = {}
    for fi in files:
        parts = Path(fi.rel_path).parts
        dir_key = str(Path(*parts[:-1])) if len(parts) > 1 else "."
        dir_map.setdefault(dir_key, []).append(fi)

    def _add(line: str) -> bool:
        nonlocal used
        cost = len(line) + 1
        if used + cost > char_budget:
            return False
        lines.append(line)
        used += cost
        return True

    for dir_key in dir_map:
        if not _add(f"\n{dir_key}/"):
            break

        for fi in dir_map[dir_key]:
            fname     = Path(fi.rel_path).name
            hub_mark  = " ⭐" if fi.is_hub() else ""
            if not _add(f"  {fname}{hub_mark}"):
                break

            # Group symbols: classes first, then functions
            classes   = [s for s in fi.symbols if s.kind == "class"]
            functions = [s for s in fi.symbols if s.kind in ("function", "async_function")]

            for cls in classes:
                if not _add(f"    class {cls.name}"):
                    break
                # Show methods under the class
                methods = [s for s in fi.symbols
                           if s.kind == "method" and s.parent == cls.name]
                for m in methods[:6]:    # cap at 6 methods per class
                    if not _add(f"      {m.name}({m.args})"):
                        break

            for fn in functions[:4]:     # cap at 4 top-level functions
                prefix = "async def" if fn.kind == "async_function" else "def"
                if not _add(f"    {prefix} {fn.name}({fn.args})"):
                    break

    return "\n".join(lines)


# ── Public API ────────────────────────────────────────────────────────────────

class RepoMap:
    """
    Aider-style Repository Map.

    Scans a project directory once, caches the result, and renders a
    token-efficient tree of the full project architecture for LLM injection.

    Usage:
        repo_map = RepoMap("/path/to/project")
        prompt_injection = repo_map.build(query="how does stream_handle work?")
        # Inject prompt_injection into the system prompt
    """

    def __init__(self, root: str, token_budget: int = _DEFAULT_TOKEN_BUDGET) -> None:
        self._root         = str(Path(root).expanduser().resolve())
        self._token_budget = token_budget
        self._cache_files: List[FileInfo]  = []
        self._cache_mtime: float           = -(_CACHE_TTL + 1)  # forces scan on first call
        self._cache_hash:  str             = ""
        self._lock = threading.Lock()      # shared between request threads

    def _project_hash(self) -> str:
        """
        Compute a lightweight fingerprint of the project state.
        Changes when any file is added, removed, or modified.
        """
        h = hashlib.md5()
        for dirpath, dirnames, filenames in os.walk(self._root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SKIP_DIRS
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix in _SUPPORTED_EXTS:
                    try:
                        mtime = fpath.stat().st_mtime
                        h.update(f"{fpath}:{mtime:.0f}".encode())
                    except OSError:
                        pass
        return h.hexdigest()[:16]

    def _scan(self) -> List[FileInfo]:
        """Walk the project and parse all source files."""
        root    = Path(self._root)
        result: List[FileInfo] = []

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _SKIP_DIRS and not d.endswith(".egg-info")
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix not in _SUPPORTED_EXTS:
                    continue
                try:
                    rel = str(fpath.relative_to(root))
                except ValueError:
                    rel = str(fpath)

                fi = _scan_file(str(fpath), rel)
                if fi:
                    result.append(fi)

        _score_references(result)
        return result

    def _get_files(self) -> List[FileInfo]:
        """Return cached file list, refreshing if the project has changed."""
        with self._lock:
            now = time.monotonic()
            if now - self._cache_mtime > _CACHE_TTL:
                new_hash = self._project_hash()
                if new_hash != self._cache_hash:
                    self._cache_files = self._scan()
                    self._cache_hash  = new_hash
                self._cache_mtime = now
            return self._cache_files

    def build(self, query: Optional[str] = None) -> str:
        """
        Build the repo map string for injection into the LLM system prompt.

        Args:
            query: Optional — if provided, files most relevant to the query
                   are ranked first in the map (query-aware mode).

        Returns:
            A compact tree string, always within the configured token budget.
        """
        files = self._get_files()
        if not files:
            return ""

        if query and query.strip():
            ranked = _bm25_rank_files(files, query)
            ordered = [fi for _, fi in ranked]
        else:
            # Default: hub files first, then alphabetical
            ordered = sorted(files, key=lambda f: (-f.ref_score, f.rel_path))

        tree = _render_tree(ordered, self._root, self._token_budget)
        header = (
            f"### Project Repo Map ({len(files)} files"
            + (f", query-ranked: '{query[:40]}'" if query else "")
            + ")\n"
        )
        return header + tree

    def format_for_prompt(self, query: Optional[str] = None) -> str:
        """
        Wrap the repo map in a clear section for the system prompt.
        Returns empty string if the project has no source files.
        """
        tree = self.build(query=query)
        if not tree:
            return ""

        return (
            "\n━━━ GLOBAL PROJECT ARCHITECTURE (Repo Map) ━━━\n"
            "Use this map to navigate the codebase. ⭐ = hub file (imported by many others).\n"
            f"{tree}\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        )

    @property
    def root(self) -> str:
        return self._root
