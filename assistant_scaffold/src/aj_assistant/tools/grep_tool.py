"""
GrepTool — Searches across your entire codebase for patterns.
Aj uses this to find functions, variable names, or error messages across 1000s of files.
"""

import re
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class GrepMatch:
    file: str
    line_number: int
    line_content: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line_number}: {self.line_content.strip()}"


@dataclass
class GrepResult:
    success: bool
    matches: List[GrepMatch] = field(default_factory=list)
    query: str = ""
    searched_files: int = 0
    message: str = ""

    def __str__(self) -> str:
        if not self.success:
            return f"❌ {self.message}"
        if not self.matches:
            return f"No matches found for '{self.query}' in {self.searched_files} files."
        lines = [f"Found {len(self.matches)} match(es) for '{self.query}':\n"]
        for m in self.matches[:50]:  # cap at 50 results
            lines.append(f"  {m}")
        if len(self.matches) > 50:
            lines.append(f"  ... and {len(self.matches) - 50} more.")
        return "\n".join(lines)


class GrepTool:
    """
    Searches files for a pattern — like ripgrep or grep, but Python-native.
    Aj uses this to instantly find relevant code across large projects.
    """

    name = "grep"
    description = (
        "Searches for a string or regex pattern across files in a directory. "
        "Use this to find functions, class names, error strings, or any text in a codebase."
    )

    SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", "dist", "build", ".mypy_cache",
                 ".next", "out", "target"}
    SKIP_EXTS = {".pyc", ".pyo", ".so", ".dylib", ".png", ".jpg", ".jpeg", ".gif",
                 ".pdf", ".zip", ".tar", ".gz", ".mp4", ".mov", ".db", ".sqlite"}

    def run(
        self,
        pattern: str,
        path: str = ".",
        case_sensitive: bool = False,
        include_ext: Optional[str] = None,   # e.g. ".py"
        max_results: int = 100,
    ) -> GrepResult:
        """
        Search for pattern across all files under path.

        Args:
            pattern: String or regex to search for.
            path: Root directory (or single file) to search in.
            case_sensitive: If True, match case exactly.
            include_ext: Only search files with this extension (e.g. ".py").
            max_results: Stop after this many matches.
        """
        try:
            flags = 0 if case_sensitive else re.IGNORECASE
            compiled = re.compile(pattern, flags)
        except re.error as e:
            return GrepResult(success=False, query=pattern, message=f"Invalid regex: {e}")

        root = Path(path).expanduser().resolve()
        matches: List[GrepMatch] = []
        searched = 0

        files = [root] if root.is_file() else self._iter_files(root, include_ext)

        for filepath in files:
            searched += 1
            try:
                text = filepath.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(text.splitlines(), start=1):
                    if compiled.search(line):
                        matches.append(GrepMatch(
                            file=str(filepath.relative_to(root) if not root.is_file() else filepath),
                            line_number=i,
                            line_content=line,
                        ))
                        if len(matches) >= max_results:
                            return GrepResult(success=True, matches=matches,
                                              query=pattern, searched_files=searched)
            except Exception:
                continue

        return GrepResult(success=True, matches=matches, query=pattern, searched_files=searched)

    def _iter_files(self, root: Path, include_ext: Optional[str]):
        """Walk the directory tree, skipping irrelevant dirs/files."""
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in self.SKIP_DIRS]
            for fname in filenames:
                p = Path(dirpath) / fname
                if p.suffix in self.SKIP_EXTS:
                    continue
                if include_ext and p.suffix != include_ext:
                    continue
                yield p
