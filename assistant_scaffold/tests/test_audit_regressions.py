"""
Regression tests for the bugs fixed in the end-to-end audit.

Every store and database lives in tmp_path, and embeddings are computed locally:
no network, no LLM and no access to the user's ~/.aj data.
"""

import asyncio
import hashlib
import os
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from aj_assistant.agent import nlu_classifier as nlu
from aj_assistant.agent.graph_loop import GraphAgentLoop
from aj_assistant.agent.models import parse_tool_call
from aj_assistant.agent.nodes.reflector_node import MAX_STEPS
from aj_assistant.agent.orchestrator import _iterate_sync
from aj_assistant.config import Settings
from aj_assistant.context.repo_map import RepoMap
from aj_assistant.llm.base import Message
from aj_assistant.llm.router import ModelRouter
from aj_assistant.memory.manager import KEEP_RECENT, MemoryManager
from aj_assistant.retrieval import indexer as indexer_module
from aj_assistant.retrieval.qdrant_store import QdrantMemoryStore, _point_id
from aj_assistant.tools.mcp_client import MCPClientSync
from aj_assistant.tools.web_scraper import TextExtractor

BASH_CALL = "<tool_call><name>bash</name><command>ls</command></tool_call>"


def _reply(content):
    return MagicMock(content=content, model="mock")


def _fake_embed(self, texts):
    return [[b / 255 - 0.5 for b in hashlib.sha256(t.encode()).digest()] * 24 for t in texts]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(QdrantMemoryStore, "_embed", _fake_embed)
    with QdrantMemoryStore(db_path=tmp_path / "qdrant") as s:
        yield s


# ── Agent loop ────────────────────────────────────────────────────────────────

def _run_and_record(replies, tool_output="", history=None):
    seen, queue = [], iter(replies)
    llm, tools = MagicMock(), MagicMock()

    def chat(messages):
        seen.append([(m.role, m.content) for m in messages])
        return _reply(next(queue))

    llm.chat.side_effect = chat
    tools.run.return_value = tool_output
    GraphAgentLoop(llm, tools).run("THE TASK", history=history)
    return seen


def test_agent_gets_instructions_and_task_when_there_is_history():
    history = [Message("user", "old question"), Message("assistant", "old answer")]
    first = _run_and_record(["[DONE: x]"], history=history)[0]
    assert [role for role, _ in first] == ["system", "user", "assistant", "user"]
    assert first[-1][1] == "THE TASK"
    assert len(history) == 2


@pytest.mark.parametrize("output, expected", [("FILE LIST", "FILE LIST"), ("", "(no output)")])
def test_agent_sees_successful_tool_output(output, expected):
    second = _run_and_record([BASH_CALL, "[DONE: x]"], tool_output=output)[1]
    assert expected in second[-1][1]


def test_agent_stops_at_its_own_step_limit():
    llm, tools = MagicMock(), MagicMock()
    llm.chat.return_value = _reply(BASH_CALL)
    tools.run.return_value = "ok"
    assert f"{MAX_STEPS}-step limit" in GraphAgentLoop(llm, tools).run("q")
    assert llm.chat.call_count == MAX_STEPS


def test_json_tool_calls():
    call = parse_tool_call('Running: {"name": "bash", "arguments": {"command": "echo {}"}}')
    assert (call.name, call.command) == ("bash", "echo {}")
    call = parse_tool_call('{"function": {"name": "grep", "arguments": "{\\"query\\": \\"x\\"}"}}')
    assert (call.name, call.query) == ("grep", "x")
    assert parse_tool_call('{"name": "list_dir"}').name == "list_dir"
    assert parse_tool_call('Your package.json: {"name": "my-app", "version": "1"}') is None
    assert parse_tool_call('{"name": "x", "arguments": ["not", "a", "dict"]}') is None


# ── Confirmation and intents ──────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "yes", "Yes!", "ok", "go ahead", "yes please", "yes, do it", "sure, go ahead",
    "ok go", "let's go", "let\u2019s go", "yes open it", "sounds good",
])
def test_approvals(text):
    assert nlu.is_yes(text) and not nlu.is_no(text)


@pytest.mark.parametrize("text", [
    "no", "no, that's not right", "don't go", "don\u2019t do it", "not ok", "cancel", "yes no wait",
])
def test_refusals_never_approve(text):
    assert nlu.is_no(text) and not nlu.is_yes(text)


@pytest.mark.parametrize("text", [
    "ok what's the weather", "is that right?", "yes but use safari instead",
    "go to youtube and play music", "how do I execute a script", "",
])
def test_new_requests_are_neither_yes_nor_no(text):
    assert not nlu.is_yes(text) and not nlu.is_no(text)


def _fast_action(query):
    intents = nlu._fast_intent(query)
    return intents[0]["action"] if intents else None


def test_fast_intents_only_take_unambiguous_questions():
    for q in ("what time is it", "what's the time?", "what is the current time", "current time now"):
        assert _fast_action(q) == "get_datetime", q
    for q in ("what time is it in london", "what is the time complexity of quicksort"):
        assert _fast_action(q) != "get_datetime", q
    assert nlu._fast_intent("weather in chennai today")[0]["params"]["city"] == "chennai"
    assert nlu._fast_intent("what's the weather today")[0]["params"]["city"] == "current location"
    for q in ("build a weather app", "set temperature to 0.2"):
        assert _fast_action(q) != "get_weather", q


def test_actions_tolerate_nulls_and_return_text():
    assert nlu.execute_action("open_url", {"query": None, "page": None, "url": None})
    with patch("urllib.request.urlopen", side_effect=OSError("offline")):
        assert isinstance(nlu.execute_action("web_search", {"query": "x"}), str)
    with patch.object(nlu, "_run_mct", side_effect=lambda *a: a[-1]):
        assert nlu.execute_action("youtube_navigate", {}) == "https://www.youtube.com"
        assert nlu.execute_action("youtube_navigate", {"page": "history"}).endswith("/feed/history")


def test_mode_keywords_match_words_not_fragments():
    router = ModelRouter(object())
    assert router.detect_mode("build a cli tool") == "coding"
    assert router.detect_mode("fix the linux preview script") == "coding"
    assert router.detect_mode("improve the ui") == "design"
    assert router.detect_mode("add two components") == "design"


def test_documented_sandbox_image_variable_is_used(monkeypatch):
    monkeypatch.setenv("AJ_SANDBOX_IMAGE", "example:tag")
    assert Settings().sandbox_image == "example:tag"


# ── Streaming bridge ──────────────────────────────────────────────────────────

def test_cancelled_stream_releases_its_threads():
    release = threading.Event()

    def slow():
        yield "a"
        release.wait(5)
        yield "b"

    async def consume():
        async for _ in _iterate_sync(slow):
            pass

    async def main():
        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        release.set()

    started = time.monotonic()
    before = set(threading.enumerate())
    asyncio.run(main())     # Python 3.9+ joins the executor here, so a leak would hang
    assert time.monotonic() - started < 4
    assert not [t for t in set(threading.enumerate()) - before if "asyncio" in t.name]


# ── Memory ────────────────────────────────────────────────────────────────────

def test_history_keeps_order_within_one_second(tmp_path):
    async def main():
        async with await MemoryManager.create("s", tmp_path / "m.sqlite", MagicMock()) as mem:
            for i in range(4):
                await mem.save_turn("user", f"q{i}")
                await mem.save_turn("assistant", f"a{i}")
            return [m["content"] for m in await mem.get_recent(4)]

    assert asyncio.run(main()) == ["q2", "a2", "q3", "a3"]


def test_compression_summarizes_every_turn_it_deletes(tmp_path):
    prompts = []

    async def main():
        async with await MemoryManager.create("s", tmp_path / "m.sqlite", MagicMock()) as mem:
            for i in range(100):
                await mem.save_turn("user", f"turn-{i};")
            with patch("aj_assistant.memory.manager._call_llm_sync",
                       side_effect=lambda llm, p: prompts.append(p) or "summary"):
                await mem.compress_history(None)
            return [m["content"] for m in await mem.get_recent(200)]

    kept = asyncio.run(main())
    assert kept == [f"turn-{i};" for i in range(100 - KEEP_RECENT, 100)]
    assert all(f"turn-{i};" in prompts[0] for i in range(100 - KEEP_RECENT))


# ── Vector store ──────────────────────────────────────────────────────────────

def _chunk(cid, text, **extra):
    return {"chunk_id": cid, "text": text, "raw_text": text, **extra}


def test_search_works_across_instances_and_threads(store):
    added = []
    chunks = [_chunk("doc:a", "alpha beta"), _chunk("doc:b", "delta epsilon")]
    worker = threading.Thread(target=lambda: added.append(store.upsert(chunks)))
    worker.start()
    worker.join()
    assert added == [2]

    other = QdrantMemoryStore(db_path=store._db_path)
    assert other.search_dense("alpha beta")[0].chunk_id == "doc:a"
    assert [r.chunk_id for r in other.search_sparse("epsilon")] == ["doc:b"]
    assert other.search_hybrid("epsilon")


def test_failed_query_embedding_falls_back_to_keywords(store, monkeypatch):
    store.upsert([_chunk("doc:a", "alpha beta"), _chunk("doc:b", "delta epsilon")])
    monkeypatch.setattr(QdrantMemoryStore, "_embed", lambda self, t: [[0.0] * 768 for _ in t])
    assert store.search_dense("epsilon") == []
    assert [r.chunk_id for r in store.search_hybrid("epsilon")] == ["doc:b"]


def test_store_paths_are_separate_and_reopenable(store, tmp_path):
    store.upsert([_chunk("doc:a", "alpha beta")])
    with QdrantMemoryStore(db_path=tmp_path / "other") as other:
        assert other.count() == 0
    store.close()
    with QdrantMemoryStore(db_path=store._db_path) as reopened:
        assert reopened.count() == 1


def test_point_ids_match_between_processes():
    code = "from aj_assistant.retrieval.qdrant_store import _point_id; print(_point_id('doc:x'))"
    env = {**os.environ, "PYTHONHASHSEED": "123", "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code],
                         env=env, capture_output=True, text=True, check=True)
    assert int(out.stdout.split()[-1]) == _point_id("doc:x")


def test_memory_search_is_not_crowded_out_by_code(store, tmp_path):
    store.upsert([_chunk(f"doc:{i}", "deploy the server", labels=["Document"]) for i in range(20)])
    store.upsert([_chunk("turn:1", "how we deploy the server", labels=["EpisodicTurn"])])

    async def main():
        async with await MemoryManager.create("s", tmp_path / "m.sqlite", store) as mem:
            return await mem.search_memory("deploy the server", k=3)

    assert [m["content"] for m in asyncio.run(main())] == ["how we deploy the server"]


# ── Indexing and repo map ─────────────────────────────────────────────────────

def test_office_files_are_parsed_not_read_as_bytes(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["name", "qty"])
    book.active.append(["widget", 3])
    book.save(tmp_path / "s.xlsx")
    chunks = indexer_module._chunk_file_worker(str(tmp_path / "s.xlsx"))
    assert "widget" in chunks[0].raw_text and "PK\x03" not in chunks[0].raw_text


def test_upload_indexes_only_that_document(store):
    indexer = indexer_module.CodebaseIndexer(db_path=store._db_path)
    assert indexer.index_document("note.txt", "short note") == 1
    assert indexer.index_document("note.txt", "a different note") == 1
    assert store.count() == 2


def test_build_output_is_not_indexed(tmp_path):
    for folder in ("src", ".next", "target", "node_modules"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.js").write_text("const a = 1;")
    assert [p.parent.name for p in indexer_module._collect_paths(tmp_path)] == ["src"]


def test_repo_map_finds_hubs_and_puts_relevant_files_first(tmp_path):
    for folder in ("aaa", "zzz"):
        (tmp_path / folder).mkdir()
    (tmp_path / "zzz" / "models.py").write_text("class Invoice:\n    def total(self): pass\n")
    for name in ("one", "two"):
        (tmp_path / "aaa" / f"{name}.py").write_text("from zzz.models import Invoice\ndef go(): pass\n")
    text = RepoMap(str(tmp_path)).build(query="invoice")
    assert "models.py ⭐" in text
    assert text.index("zzz/") < text.index("aaa/")
    assert "def total" not in text      # a method, listed only under its class


# ── Tools ─────────────────────────────────────────────────────────────────────

def test_scraper_keeps_words_apart_and_skips_hidden_text():
    def extract(html):
        parser = TextExtractor()
        parser.feed(html)
        return " ".join("".join(parser.text).split())

    assert extract("<p>foo <b>bar</b> baz</p>") == "foo bar baz"
    assert extract("<head><title>t</title><meta charset=u></head><body><p>hi") == "hi"
    assert extract("<nav>a<script>b</script>c</nav><p>shown") == "shown"


MCP_SERVER = textwrap.dedent("""
    import json, sys
    sys.stderr.write("x" * 300000); sys.stderr.flush()
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        if msg["method"] == "tools/list":
            result = {"tools": [{"name": "big"}]}
        elif msg["method"] == "tools/call":
            if msg["params"]["name"] == "die":
                sys.exit(1)
            result = {"content": [{"type": "text", "text": "y" * 200000}]}
        else:
            result = {}
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
""")


def test_sync_mcp_client_against_a_real_process():
    client = MCPClientSync([sys.executable, "-c", MCP_SERVER])

    async def from_a_running_loop():
        return client.list_tools()

    client.start()
    process = client._client._process
    try:
        assert asyncio.run(from_a_running_loop()) == [{"name": "big"}]
        assert len(client.call_tool("big", {})["content"][0]["text"]) == 200000
        started = time.monotonic()
        with pytest.raises(ConnectionError):
            client.call_tool("die", {})
        assert time.monotonic() - started < 5
    finally:
        client.stop()
    assert process.returncode is not None


def test_spotify_command_runs():
    from aj_assistant.tools import mac_control
    with patch.object(mac_control.subprocess, "Popen") as popen:
        mac_control.SHORTCUTS["spotify"]([])
    popen.assert_called_once_with(["open", "-a", "Spotify"])


def test_temporal_edit_arguments_reach_the_tool(tmp_path):
    from aj_assistant.temporal import activities
    target = tmp_path / "f.txt"
    target.write_text("old text")
    result = asyncio.run(activities.execute_tool_activity({
        "name": "file_edit",
        "parameters": {"path": str(target), "old_str": "old", "new_str": "new"},
    }))
    assert result["error"] is None
    assert target.read_text() == "new text"
