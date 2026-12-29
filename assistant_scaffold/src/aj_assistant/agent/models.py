"""
agent/models.py — Canonical Data Models & Parsers for the Graph Agent

This module is the single source of truth for:
  - ToolCall dataclass (parsed LLM tool call)
  - FileSnapshot / VerificationResult (Capybara SWD protocol)
  - XML tool-call parsers (parse_tool_call, parse_all_tool_calls, parse_done_block)

All agent nodes (planner_node, tool_node, temporal activities) import
from HERE — never from the legacy loop.py.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import os


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class ToolCall:
    """Parsed LLM tool-call request."""
    name:    str
    command: Optional[str] = None
    path:    Optional[str] = None
    content: Optional[str] = None
    query:   Optional[str] = None
    old_str: Optional[str] = None
    new_str: Optional[str] = None
    kwargs:  dict = field(default_factory=dict)


@dataclass
class FileSnapshot:
    """SHA-256 snapshot of a file taken before/after a write operation."""
    path:            str
    exists:          bool
    size:            int
    sha256:          str
    content_preview: str   # first 120 chars for correction context


@dataclass
class VerificationResult:
    """Result of post-write filesystem verification (Capybara SWD protocol)."""
    path:   str
    status: str    # "verified" | "missing" | "empty" | "unchanged" | "syntax_error"
    detail: str    # human-readable explanation


# ── Filesystem Helpers ────────────────────────────────────────────────────────

def _expand_path(raw_path: str) -> str:
    """Normalize ~ and env vars in a path."""
    return str(Path(os.path.expanduser(os.path.expandvars(raw_path))).resolve())


def snapshot(raw_path: str) -> FileSnapshot:
    """Take a SHA-256 snapshot of a file. Never throws."""
    try:
        abs_path = _expand_path(raw_path)
        p = Path(abs_path)
        if not p.exists():
            return FileSnapshot(path=abs_path, exists=False, size=0, sha256="", content_preview="")
        data    = p.read_bytes()
        sha     = hashlib.sha256(data).hexdigest()
        preview = data[:120].decode("utf-8", errors="replace")
        return FileSnapshot(path=abs_path, exists=True, size=len(data), sha256=sha, content_preview=preview)
    except Exception as e:
        return FileSnapshot(path=str(raw_path), exists=False, size=0, sha256="",
                            content_preview=f"[snapshot error: {e}]")


def verify_write(before: FileSnapshot, after: FileSnapshot, path: str) -> VerificationResult:
    """Compare before/after snapshots to verify a file_write was successful."""
    if not after.exists:
        return VerificationResult(path=path, status="missing",
                                  detail=f"File NOT created: '{after.path}' does not exist after write.")
    if after.size == 0:
        return VerificationResult(path=path, status="empty",
                                  detail=f"File exists but is EMPTY after write: '{after.path}'.")
    if before.sha256 and after.sha256 == before.sha256:
        return VerificationResult(path=path, status="unchanged",
                                  detail=f"File content IDENTICAL to before write: '{after.path}'.")
    if after.path.endswith(".py"):
        try:
            import ast as _ast
            _ast.parse(Path(after.path).read_text(encoding="utf-8"), filename=after.path)
        except SyntaxError as e:
            return VerificationResult(path=path, status="syntax_error",
                                      detail=f"SyntaxError on line {e.lineno}: {e.msg}")
    return VerificationResult(
        path=path, status="verified",
        detail=f"Verified: '{after.path}' — {after.size} bytes, SHA-256 {after.sha256[:12]}..."
    )


# ── XML Tool-Call Parsers ─────────────────────────────────────────────────────

def parse_tool_call(text: str) -> Optional[ToolCall]:
    """
    Parse the first <tool_call> block in an LLM response.
    Falls back to JSON-format tool call detection if XML is not found.
    This ensures compatibility with Nemotron, Llama, and OpenAI-style outputs.
    """
    # ── Primary: XML format ──────────────────────────────────────────────────
    block_m = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if block_m:
        result = _parse_block(block_m.group(1))
        if result:
            return result

    # ── Fallback: JSON format {"name": ..., "arguments": {...}} ──────────────
    return _parse_json_tool_call(text)


def _parse_json_tool_call(text: str) -> Optional[ToolCall]:
    """
    Find the first JSON object shaped like a tool call: a string "name"/"tool"
    plus an arguments object. A bare {"name": "x"} only counts when it is the
    whole reply, so ordinary JSON in an answer is not mistaken for a call.
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            obj, end = None, start
        if isinstance(obj, dict):
            name = obj.get("name") or obj.get("tool")
            args = next((obj[k] for k in ("arguments", "parameters", "kwargs") if k in obj), None)
            if isinstance(args, str):   # OpenAI encodes arguments as a JSON string
                args = safe_parse_kwargs(args)
            if args is None and len(obj) == 1 and text.strip() == text[start:end]:
                args = {}
            if isinstance(name, str) and name and isinstance(args, dict):
                return ToolCall(
                    name    = name,
                    command = args.get("command"),
                    path    = args.get("path"),
                    content = args.get("content"),
                    query   = args.get("query"),
                    old_str = args.get("old_str", args.get("old")),
                    new_str = args.get("new_str", args.get("new")),
                    kwargs  = args,
                )
        # Step inside this object: the call may be nested in a wrapper.
        start = text.find("{", start + 1)
    return None


def parse_all_tool_calls(text: str) -> List[ToolCall]:
    """Parse ALL <tool_call> blocks in an LLM response."""
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    calls = []
    for block in blocks:
        tc = _parse_block(block)
        if tc:
            calls.append(tc)
    return calls


def _parse_block(block: str) -> Optional[ToolCall]:
    """Parse a single raw <tool_call> inner block into a ToolCall."""
    name_m    = re.search(r"<(?:name|n)>(.*?)</(?:name|n)>", block, re.DOTALL)
    cmd_m     = re.search(r"<command>(.*?)</command>",        block, re.DOTALL)
    path_m    = re.search(r"<path>(.*?)</path>",              block, re.DOTALL)
    content_m = re.search(r"<content>(.*?)</content>",        block, re.DOTALL)
    query_m   = re.search(r"<query>(.*?)</query>",            block, re.DOTALL)
    old_m     = re.search(r"<old_str>(.*?)</old_str>",        block, re.DOTALL)
    new_m     = re.search(r"<new_str>(.*?)</new_str>",        block, re.DOTALL)
    if not name_m:
        return None
    return ToolCall(
        name    = name_m.group(1).strip(),
        command = cmd_m.group(1).strip()     if cmd_m     else None,
        path    = path_m.group(1).strip()    if path_m    else None,
        content = content_m.group(1)         if content_m else None,  # preserve whitespace
        query   = query_m.group(1).strip()   if query_m   else None,
        old_str = old_m.group(1)             if old_m     else None,
        new_str = new_m.group(1)             if new_m     else None,
    )


def parse_done_block(text: str) -> Optional[str]:
    """Extract [DONE: ...] summary. Returns None if not present."""
    m = re.search(r"\[DONE:\s*(.*?)\]", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def parse_think_block(text: str) -> str:
    """Extract <think>...</think> content."""
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def clean_response_for_display(text: str) -> str:
    """Strip internal agent scaffolding before showing text to the user."""
    text = re.sub(r"<think>.*?</think>",        "", text, flags=re.DOTALL)
    text = re.sub(r"<tool_call>.*?</tool_call>","", text, flags=re.DOTALL)
    text = re.sub(r"\[DONE:\s*",                "", text, flags=re.IGNORECASE)
    text = re.sub(r"\]$",                       "", text.strip())
    return text.strip()


def safe_parse_kwargs(raw: str) -> dict:
    """
    Safely parse an LLM-generated kwargs string.
    Never uses eval(). Falls back to {"query": raw} on failure.
    """
    raw = raw.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError, SyntaxError):
        pass
    return {"query": raw}
