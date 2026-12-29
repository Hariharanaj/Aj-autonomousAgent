"""
Aj Agent Orchestrator — with Universal Confirmation System.

Pipeline for every query:
  0. Check if user is responding YES/NO to a pending action
  1. Layer 1: IntentDispatcher (regex, 0ms) — obvious direct commands
  2. Layer 1.5: NLU Classifier (LLM JSON, ~1s) — understand intent + generate description
     → If requires_confirmation: ask user, store as pending action
     → If no confirmation needed: execute immediately
  3. Layer 2: GraphAgentLoop (LangGraph) — coding, research, complex tasks
"""

import asyncio
import queue
import re
import threading
from dataclasses import dataclass, field
import os

from aj_assistant.llm.router import ModelRouter
from aj_assistant.llm.base import Message
from aj_assistant.memory.manager import MemoryManager
from aj_assistant.retrieval.service import RetrievalService
from aj_assistant.tools.registry import ToolRegistry
from aj_assistant.context.repo_map import RepoMap
from aj_assistant.agent.graph_loop import GraphAgentLoop
from aj_assistant.agent.nlu_classifier import (
    classify_intents, execute_action, is_yes, is_no
)
from aj_assistant.prompts.fast_prompt import get_fast_prompt
from aj_assistant.context.repo_map import RepoMap          # ← Phase 3: Repo Map
from aj_assistant.graph.knowledge_graph import KnowledgeGraph  # ← Phase 5: KG


async def _iterate_sync(stream_factory):
    """Bridge a blocking provider/tool generator without blocking FastAPI."""
    items = queue.Queue(maxsize=32)
    stop = threading.Event()

    def publish(item) -> None:
        while not stop.is_set():
            try:
                items.put(item, timeout=0.25)
                return
            except queue.Full:
                continue

    def pump() -> None:
        try:
            for item in stream_factory():
                if stop.is_set():
                    return
                publish(("item", item))
        except BaseException as exc:
            publish(("error", exc))
        finally:
            publish(("done", None))

    worker = asyncio.create_task(asyncio.to_thread(pump))
    try:
        while True:
            kind, value = await asyncio.to_thread(items.get)
            if kind == "done":
                break
            if kind == "error":
                raise value
            yield value
    finally:
        stop.set()
        # If the consumer was cancelled, a thread may still be blocked in
        # items.get() and pump() no longer publishes. Wake it, or it leaks.
        # A full queue means nothing is blocked.
        try:
            items.put_nowait(("done", None))
        except queue.Full:
            pass
        worker.cancel()


# Questions that need to know about the user's code, not just about coding
_PROJECT_QUESTION_RE = re.compile(
    r"\b(?:project|repo|repository|codebase|architecture|aj)\b"
    r"|\b(?:this|my|our|the|which)\s+(?:app|code|files?|folder|modules?|class|function|backend|frontend|server|ui|tests?)\b"
    r"|\b[\w/-]+\.(?:py|tsx?|jsx?|mjs|rs|json|ya?ml|toml|md|css|html)\b"
    r"|\b[a-z]+_[a-z_]+\b|\b[A-Z][a-z]+[A-Z]\w+\b"       # snake_case, CamelCase
)


def _is_project_question(query: str) -> bool:
    return bool(_PROJECT_QUESTION_RE.search(query) or _PROJECT_QUESTION_RE.search(query.lower()))


# ── Shared read-mostly services ───────────────────────────────────────────────
# The API builds one orchestrator per request. These hold no per-conversation
# state, so sharing them keeps the repo-map cache warm between requests.
_shared_services: dict = {}
_shared_services_lock = threading.Lock()


def _get_shared_services(project_root: str) -> tuple:
    """Return (retrieval, repo_map, knowledge_graph) for a project root."""
    with _shared_services_lock:
        if project_root not in _shared_services:
            _shared_services[project_root] = (
                RetrievalService(),
                RepoMap(project_root, token_budget=2000),
                KnowledgeGraph(),
            )
        return _shared_services[project_root]


# ── Confirmation message templates ────────────────────────────────────────────

def _confirmation_prompt(description: str) -> str:
    return (
        f"🔍 Got it. Here's what I'm about to do:\n\n"
        f"**{description}**\n\n"
        f"Should I proceed? Reply **yes** to confirm or **no** to cancel."
    )


def _confirmed_response(description: str, result: str) -> str:
    return f"✅ Done — {description}\n\n{result}"


def _cancelled_response() -> str:
    return "Okay, I've cancelled that. Let me know if you'd like to do something else."


# ── Orchestrator ───────────────────────────────────────────────────────────────

@dataclass
class AgentOrchestrator:
    settings: object
    use_full_prompt: bool = False
    _router: ModelRouter = field(init=False)
    _tools: ToolRegistry = field(init=False)
    # Removed legacy IntentDispatcher
    _retrieval: RetrievalService = field(init=False)
    _memory: MemoryManager = field(init=False)
    _repo_map: RepoMap = field(init=False)              # ← Phase 3
    _kg: KnowledgeGraph = field(init=False)              # ← Phase 5

    def __post_init__(self) -> None:
        self._router     = ModelRouter(self.settings)
        self._tools      = ToolRegistry()
        # Legacy intent dispatcher removed
        # NOTE: _memory is injected by the caller (server.py) after async creation.
        # Do NOT call asyncio.get_event_loop().run_until_complete() here — the
        # FastAPI event loop is already running and this will raise RuntimeError.
        self._memory     = None  # type: ignore[assignment]
        # Phase 3: point RepoMap at src/ (agent/ → aj_assistant/ → src/)
        _src_root = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../")
        )
        _project_root = os.environ.get("AJ_PROJECT_ROOT", _src_root)
        # Phase 5: Knowledge Graph
        self._retrieval, self._repo_map, self._kg = _get_shared_services(_project_root)
        with _shared_services_lock:     # concurrent first requests build it once
            self._init_knowledge_graph(_project_root)

    @property
    def router(self) -> ModelRouter:
        return self._router

    def _init_knowledge_graph(self, project_root: str) -> None:
        """
        Build the knowledge graph from the repo map and train embeddings.
        Runs synchronously at startup — all steps degrade gracefully.
        Phase 5: GraphSAGE + node2vec embeddings for relationship inference.
        """
        try:
            # Skip if already populated (cached from previous run)
            if self._kg.is_built:
                return

            # Build from repo map (fast — no Ollama calls yet)
            stats = self._kg.build_from_repo_map(self._repo_map)
            if not stats.get("nodes"):
                return

            # Semantic facts are now in QdrantMemoryStore — no separate ingest needed

            # Train GraphSAGE + node2vec (CPU-only numpy, ~2-5s for 50-node graph)
            train_stats = self._kg.train_embeddings()
            print(
                f"  🧠 KG trained: {train_stats.get('nodes', 0)} embedded nodes | "
                f"GraphSAGE + node2vec ✅"
            )
        except Exception:
            pass   # KG is never critical — degrade silently

    def _resolve_lane(self, mode: str, query: str, deep: bool) -> tuple:
        """Return (mode, deep) for a request."""
        requested_mode = mode
        if mode == "auto" or mode not in ("coding", "research", "design"):
            mode = self._router.detect_mode(query)
        deep = deep or (
            requested_mode in ("coding", "research", "design")
            or self._router.should_use_deep(query, requested_mode)
        )
        return mode, deep

    def _get_llm(self, mode: str, query: str, deep: bool = False):
        mode, deep = self._resolve_lane(mode, query, deep)
        return self._router.get_llm(mode=mode, query=query, deep=deep), mode

    def _get_chat_llm(self, mode: str, query: str, deep: bool = False):
        """Model for direct answers. Quick chat skips hidden reasoning; deep keeps it."""
        mode, deep = self._resolve_lane(mode, query, deep)
        return self._router.get_llm(mode=mode, query=query, deep=deep, thinking=deep)

    def _get_classifier_llm(self):
        """Intent classification runs before every reply, so it is always the quick lane."""
        return self._router.get_llm(mode="chat", deep=False, thinking=False)

    # ── Non-streaming handle ──────────────────────────────────────────────────

    def handle(self, payload: dict) -> dict:
        """Non-streaming handle — used for --no-stream mode."""
        mode  = payload.get("mode", "auto")
        query = payload.get("query", "")
        deep  = payload.get("deep", self.use_full_prompt)

        if not query.strip():
            return {"error": "Query cannot be empty."}

        # ── Step 0: Check for pending action confirmation ──────────────────
        import asyncio
        pending = asyncio.get_event_loop().run_until_complete(self._memory.get_pending_action())
        if pending:
            if is_yes(query):
                asyncio.get_event_loop().run_until_complete(self._memory.clear_pending_action())
                if pending["action"] == "multi_action":
                    results = []
                    for act in pending["params"].get("actions", []):
                        if act.get("is_agentic", False):
                            pass
                        else:
                            res = execute_action(act["action"], act.get("params", {}))
                            results.append(f"✅ {act.get('description')} -> {res}")
                    response = "\n\n".join(results)
                    asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
                    asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", response))
                    return {"mode": "action", "model": "confirmed", "query": query,
                            "response": response, "prompt_mode": "confirmation",
                            "prompt_chars": 0, "tokens": {"input": 0, "output": 0}}
                
                result = execute_action(pending["action"], pending["params"])
                response = _confirmed_response(pending["description"], result or "")
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", response))
                return {"mode": "action", "model": "confirmed", "query": query,
                        "response": response, "prompt_mode": "confirmation",
                        "prompt_chars": 0, "tokens": {"input": 0, "output": 0}}
            elif is_no(query):
                asyncio.get_event_loop().run_until_complete(self._memory.clear_pending_action())
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", _cancelled_response()))
                return {"mode": "action", "model": "cancelled", "query": query,
                        "response": _cancelled_response(), "prompt_mode": "confirmation",
                        "prompt_chars": 0, "tokens": {"input": 0, "output": 0}}
            # Not yes/no — treat as new query, clear old pending
            asyncio.get_event_loop().run_until_complete(self._memory.clear_pending_action())

        # ── Layer 1: NLU classifier (Parallel Execution Plan) ──────────────
        llm, detected_mode = self._get_llm(mode, query, deep=deep)
        intents = classify_intents(query, self._get_classifier_llm())
        
        valid_actions = [i for i in intents if i.get("action", "none") != "none"]
        
        if valid_actions:
            requires_confirm = any(act.get("requires_confirmation", True) for act in valid_actions)
            if len(valid_actions) > 1:
                descriptions = [f"{i+1}. {act.get('description', 'Perform action')}" for i, act in enumerate(valid_actions)]
                full_description = "Sequence of actions:\n" + "\n".join(descriptions)
            else:
                full_description = valid_actions[0].get("description", "Perform action")

            if requires_confirm:
                asyncio.get_event_loop().run_until_complete(
                    self._memory.store_pending_action(
                        "multi_action", {"actions": valid_actions}, full_description, query
                    )
                )
                confirm_msg = _confirmation_prompt(full_description)
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", confirm_msg))
                return {"mode": "action", "model": "nlu", "query": query,
                        "response": confirm_msg, "prompt_mode": "nlu",
                        "prompt_chars": 0, "tokens": {"input": 0, "output": 0}}
            else:
                results = []
                for act in valid_actions:
                    res = execute_action(act["action"], act.get("params", {}))
                    results.append(f"✅ {act.get('description')} -> {res}")
                result_str = "\n\n".join(results)
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
                asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", result_str))
                return {"mode": "action", "model": "nlu", "query": query,
                        "response": result_str, "prompt_mode": "nlu",
                        "prompt_chars": 0, "tokens": {"input": 0, "output": 0}}

        # ── Layer 2: Direct conversational chat (action = none) ───────────
        # This handles: coding questions, factual questions, weather, explanations.
        # NEVER send these to GraphAgentLoop — it has file/bash tools that would
        # silently write to disk instead of answering in chat.
        from aj_assistant.prompts.fast_prompt import get_chat_prompt
        system_prompt = get_chat_prompt(detected_mode)
        messages = [Message(role="system", content=system_prompt)]
        for turn in asyncio.get_event_loop().run_until_complete(self._memory.get_history()):
            messages.append(Message(role=turn["role"], content=turn["content"]))
        messages.append(Message(role="user", content=query))

        response = self._get_chat_llm(mode, query, deep=deep).chat(messages)
        asyncio.get_event_loop().run_until_complete(self._memory.save_turn("user", query))
        asyncio.get_event_loop().run_until_complete(self._memory.save_turn("assistant", response.content))

        return {"mode": detected_mode, "model": response.model, "query": query,
                "response": response.content,
                "prompt_mode": "chat",
                "prompt_chars": len(system_prompt),
                "tokens": {"input": response.input_tokens, "output": response.output_tokens}}


    # ── Streaming handle (used by the UI) ─────────────────────────────────────

    async def stream_handle(self, payload: dict):
        """
        Async streaming handle — the main path for the web UI.

        Pipeline:
          Step 0: Check YES/NO for any pending action
          Layer 1: IntentDispatcher (regex, 0ms)
          Layer 1.5: NLU Classifier → confirm → store pending
          Layer 2: GraphAgentLoop (LangGraph state machine)
        """

        query = payload.get("query", "")
        mode  = payload.get("mode", "auto")
        deep  = payload.get("deep", self.use_full_prompt)

        if not query.strip():
            return

        # ── Step 0: YES/NO confirmation check ─────────────────────────────
        pending = await self._memory.get_pending_action()
        if pending:
            if is_yes(query):
                await self._memory.clear_pending_action()
                
                # Special case: multi_action
                if pending["action"] == "multi_action":
                    results = []
                    for act in pending["params"].get("actions", []):
                        if act.get("is_agentic", False):
                            yield f"⚠️ Agentic task '{act.get('description')}' skipped in multi-action.\n"
                        else:
                            res = await asyncio.to_thread(
                                execute_action, act["action"], act.get("params", {})
                            )
                            results.append(f"✅ {act.get('description')}\n{res}")
                    response = "\n\n".join(results)
                    await self._memory.save_turn("user", query)
                    await self._memory.save_turn("assistant", response)
                    yield response
                    return

                # Special case: agentic_task means launch the GraphAgentLoop
                if pending["action"] == "agentic_task":
                    original_query = pending["params"].get("query", "")
                    llm, detected_mode = self._get_llm(mode, original_query, deep=deep)
                    history = [Message(role=m["role"], content=m["content"])
                               for m in await self._memory.get_history()]
                    # ── GraphAgentLoop (LangGraph state machine — unified sole agent loop)
                    # ── Phase 3 Upgrade: Pass Repo Map into agent system prompt
                    agent = GraphAgentLoop(llm=llm, tool_registry=self._tools)
                    repo_section = ""
                    try:
                        repo_section = await asyncio.to_thread(
                            self._repo_map.format_for_prompt, query=original_query
                        )
                    except Exception:
                        pass
                    memory_context = ""
                    try:
                        memory_context = await self._memory.build_context_block(original_query)
                    except Exception:
                        pass
                    full_response = ""
                    async for token in _iterate_sync(
                        lambda: agent.run_streaming(
                            original_query, history=history,
                            repo_map_section=repo_section,
                            memory_context=memory_context,
                        )
                    ):
                        yield token
                        full_response += token
                    await self._memory.save_turn("user", query)
                    await self._memory.save_turn("assistant", full_response)
                    return
                # Special case: bash_exec — run a confirmed bash command
                if pending["action"] == "bash_exec":
                    cmd = pending["params"].get("cmd", "")
                    out = await asyncio.to_thread(self._tools.run, "bash", command=cmd)
                    response = _confirmed_response(pending["description"], out)
                    await self._memory.save_turn("user", query)
                    await self._memory.save_turn("assistant", response)
                    yield response
                    return
                # Normal single NLU action
                result = await asyncio.to_thread(
                    execute_action, pending["action"], pending["params"]
                )
                response = _confirmed_response(pending["description"], result or "")
                await self._memory.save_turn("user", query)
                await self._memory.save_turn("assistant", response)
                yield response
                return
            elif is_no(query):
                await self._memory.clear_pending_action()
                resp = _cancelled_response()
                await self._memory.save_turn("user", query)
                await self._memory.save_turn("assistant", resp)
                yield resp
                return
            # Not yes/no → new query, clear old pending
            await self._memory.clear_pending_action()

        # ── Layer 1: NLU Classifier (Parallel Execution Plan) ─────────────
        llm, detected_mode = self._get_llm(mode, query, deep=deep)
        intents = await asyncio.to_thread(
            classify_intents, query, self._get_classifier_llm()
        )
        
        valid_actions = [i for i in intents if i.get("action", "none") != "none"]

        if valid_actions:
            requires_confirm = any(act.get("requires_confirmation", True) for act in valid_actions)
            
            if len(valid_actions) > 1:
                descriptions = [f"{i+1}. {act.get('description', 'Perform action')}" for i, act in enumerate(valid_actions)]
                full_description = "Sequence of actions:\n" + "\n".join(descriptions)
            else:
                full_description = valid_actions[0].get("description", "Perform action")

            if requires_confirm:
                # Store and ask
                await self._memory.store_pending_action("multi_action", {"actions": valid_actions}, full_description, query)
                confirm_msg = _confirmation_prompt(full_description)
                await self._memory.save_turn("user", query)
                await self._memory.save_turn("assistant", confirm_msg)
                yield confirm_msg
                return
            else:
                # Execute immediately (no confirmation needed)
                INFO_ACTIONS = {"get_datetime", "get_weather", "get_clipboard", "app_list", "web_search"}
                results = []
                for act in valid_actions:
                    res = await asyncio.to_thread(
                        execute_action, act["action"], act.get("params", {})
                    )
                    if act.get("action") in INFO_ACTIONS:
                        # Info queries: return clean answer, no ✅ prefix
                        results.append(res)
                    else:
                        results.append(f"✅ {act.get('description')}\n{res}")
                result_str = "\n\n".join(results)
                await self._memory.save_turn("user", query)
                await self._memory.save_turn("assistant", result_str)
                yield result_str
                return

        # ── Layer 2: Direct chat OR Agentic Loop (decided by NLU's is_agentic) ──
        # Check the first intent for agentic flag (if action is none)
        first_intent = intents[0] if intents else {}
        is_agentic = first_intent.get("is_agentic", False)

        if is_agentic:
            # Agentic tasks also get a confirmation before the loop runs
            # so the user knows what Aj is about to do on their disk
            description = first_intent.get("description", "Execute this task autonomously")
            if first_intent.get("requires_confirmation", True):
                await self._memory.store_pending_action("agentic_task", {"query": query}, description, query)
                confirm_msg = _confirmation_prompt(description)
                await self._memory.save_turn("user", query)
                await self._memory.save_turn("assistant", confirm_msg)
                yield confirm_msg
                return

            # ── Layer 3: Graph Agent Loop (Phase 1 LangGraph upgrade) ─────
            history = [Message(role=m["role"], content=m["content"])
                       for m in await self._memory.get_history()]
            agent = GraphAgentLoop(llm=llm, tool_registry=self._tools)

            # ── Phase 3: Build query-ranked Repo Map for the agentic prompt ──
            repo_section = ""
            try:
                repo_section = await asyncio.to_thread(
                    self._repo_map.format_for_prompt, query=query
                )
            except Exception:
                pass
            memory_context = ""
            try:
                memory_context = await self._memory.build_context_block(query)
            except Exception:
                pass

            full_response = ""
            async for token in _iterate_sync(
                lambda: agent.run_streaming(
                    query, history=history,
                    repo_map_section=repo_section,
                    memory_context=memory_context,
                )
            ):
                yield token
                full_response += token

            await self._memory.save_turn("user", query)
            await self._memory.save_turn("assistant", full_response)
        else:
            # ── Direct Chat: answer coding/factual/conversational in the UI ─
            from aj_assistant.prompts.fast_prompt import get_chat_prompt as _chat
            system_prompt = _chat(detected_mode)

            # Gather repo map (Phase 3), memory (Phase 4) and knowledge graph
            # (Phase 5) at the same time, off the event loop. Each is optional:
            # a failure is returned as an exception and skipped.
            repo_section, mem_context, kg_context = await asyncio.gather(
                asyncio.to_thread(self._repo_map.format_for_prompt, query=query),
                self._memory.build_context_block(query),
                asyncio.to_thread(self._kg.format_for_prompt, query),
                return_exceptions=True,
            )
            # The local model reads about 160 tokens a second, so it gets the project
            # sections (repo map, knowledge graph) only when the question needs them.
            local_prompt = system_prompt
            local_project = _is_project_question(query)
            if repo_section and isinstance(repo_section, str):
                system_prompt += repo_section
                if local_project:
                    local_prompt += repo_section
            if mem_context and isinstance(mem_context, str):
                system_prompt += mem_context
                local_prompt += mem_context

            # ── Stage 3: Context Window Assembly — Inject uploaded documents ──
            # Documents are read in full alongside the question (not retrieved
            # at query time — that's Stage 5 RAG). The LLM's attention mechanism
            # then lets every token attend to the document content simultaneously.
            try:
                doc_context = await self._memory.build_document_context_block()
                if doc_context:
                    system_prompt = system_prompt + doc_context
                    local_prompt = local_prompt + doc_context
            except Exception:
                pass

            # ── Phase 5: Inject Knowledge Graph Context (GraphSAGE + node2vec) ─
            if kg_context and isinstance(kg_context, str):
                system_prompt = system_prompt + "\n" + kg_context
                if local_project:
                    local_prompt = local_prompt + "\n" + kg_context

            messages = [
                Message(role="system", content=system_prompt, local_content=local_prompt)
            ]
            for turn in await self._memory.get_history():
                messages.append(Message(role=turn["role"], content=turn["content"]))
            messages.append(Message(role="user", content=query))

            chat_llm = self._get_chat_llm(mode, query, deep=deep)
            full_response = ""
            async for token in _iterate_sync(lambda: chat_llm.stream(messages)):
                yield token
                full_response += token

            await self._memory.save_turn("user", query)
            await self._memory.save_turn("assistant", full_response)



    # ── Utilities ─────────────────────────────────────────────────────────────

    async def reset_memory(self) -> None:
        await self._memory.clear_session()
