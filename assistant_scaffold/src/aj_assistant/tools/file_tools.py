"""
FileTools — Gives Aj the ability to read, write, edit, and explore files.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class FileResult:
    success: bool
    content: str
    path: str
    message: str = ""

    def __str__(self) -> str:
        return self.content if self.success else f"❌ {self.message}"


class FileReadTool:
    """
    Reads files so Aj can see your code.
    Aj uses this to understand a file before editing it.
    """

    name = "file_read"
    description = (
        "Reads the content of a file at the given path. "
        "Use this before editing a file to understand its current state."
    )

    def run(self, path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> FileResult:
        """
        Read a file, optionally slicing to specific line ranges.

        Args:
            path: Absolute or relative path to the file.
            start_line: First line to read (1-indexed, inclusive).
            end_line: Last line to read (1-indexed, inclusive).
        """
        try:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                return FileResult(success=False, content="", path=str(p),
                                  message=f"File not found: {path}")
            if not p.is_file():
                return FileResult(success=False, content="", path=str(p),
                                  message=f"Path is not a file: {path}")

            text = p.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()

            if start_line is not None or end_line is not None:
                s = (start_line or 1) - 1
                e = end_line or len(lines)
                lines = lines[s:e]
                text = "\n".join(lines)

            return FileResult(success=True, content=text, path=str(p))
        except Exception as ex:
            return FileResult(success=False, content="", path=path, message=str(ex))


class FileWriteTool:
    """
    Creates or overwrites a file with the given content.
    Aj uses this to create new files from scratch.
    """

    name = "file_write"
    description = (
        "Creates or overwrites a file at the given path with the provided content. "
        "Use this to write new files or completely replace a file's contents."
    )

    def run(self, path: str, content: str) -> FileResult:
        """Write content to a file, creating parent directories if needed."""
        try:
            p = Path(path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return FileResult(success=True, content=content, path=str(p),
                              message=f"Written {len(content):,} chars to {p.name}")
        except Exception as ex:
            return FileResult(success=False, content="", path=path, message=str(ex))


class FileEditTool:
    """
    Precisely edits a file by replacing a specific string with new content.
    Aj uses this for surgical edits, like fixing a single function.
    """

    name = "file_edit"
    description = (
        "Edits a file by replacing an exact string with new content. "
        "Use this for targeted edits rather than rewriting the whole file."
    )

    def run(self, path: str, old_str: str, new_str: str) -> FileResult:
        """Replace old_str with new_str in the file at path."""
        try:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                return FileResult(success=False, content="", path=str(p),
                                  message=f"File not found: {path}")

            original = p.read_text(encoding="utf-8")
            if old_str not in original:
                return FileResult(success=False, content=original, path=str(p),
                                  message=f"Target string not found in {p.name}")

            updated = original.replace(old_str, new_str, 1)
            p.write_text(updated, encoding="utf-8")
            return FileResult(success=True, content=updated, path=str(p),
                              message=f"Edit applied to {p.name}")
        except Exception as ex:
            return FileResult(success=False, content="", path=path, message=str(ex))


class ListDirTool:
    """
    Lists files and directories so Aj can explore your project structure.
    """

    name = "list_dir"
    description = (
        "Lists all files and subdirectories in a given directory path. "
        "Use this to explore project structure before reading or editing files."
    )

    def run(self, path: str = ".", max_depth: int = 3) -> FileResult:
        """
        Recursively list files up to max_depth levels deep.
        """
        try:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                return FileResult(success=False, content="", path=str(p),
                                  message=f"Directory not found: {path}")

            lines = []
            self._walk(p, p, lines, depth=0, max_depth=max_depth)
            content = "\n".join(lines)
            return FileResult(success=True, content=content, path=str(p))
        except Exception as ex:
            return FileResult(success=False, content="", path=path, message=str(ex))

    def _walk(self, root: Path, current: Path, lines: List[str], depth: int, max_depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda x: (x.is_file(), x.name))
        except PermissionError:
            return

        SKIP = {".git", "__pycache__", ".venv", "node_modules", ".mypy_cache", "dist", "build"}
        for entry in entries:
            if entry.name in SKIP:
                continue
            indent = "  " * depth
            icon = "📄" if entry.is_file() else "📁"
            lines.append(f"{indent}{icon} {entry.name}")
            if entry.is_dir():
                self._walk(root, entry, lines, depth + 1, max_depth)
