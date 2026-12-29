"""
MCPClient — async-first rewrite.

CHANGES vs original:
  - time.sleep(0.05) in send_request() → asyncio.sleep(0.05) in async send_request()
  - All public methods are now async coroutines.
  - Reader loop moved to an asyncio Task (asyncio.StreamReader) instead of a daemon
    threading.Thread so the event loop is never blocked.
  - Backward-compat sync wrapper: MCPClientSync runs the client on its own
    background event loop, for callers that are not async yet.
"""

import asyncio
import json
import threading
from typing import Any, Dict, Optional

# asyncio's default is 64 KB per line, which large tool results exceed.
_MAX_LINE_BYTES = 16 * 1024 * 1024


class MCPClient:
    """
    Async Model Context Protocol (MCP) Client over stdio.
    Communicates using JSON-RPC 2.0 over standard input/output.

    Usage (async context):
        client = MCPClient(["uvx", "mcp-server-git", "--repository", "."])
        await client.start()
        tools = await client.list_tools()
        result = await client.call_tool("git_log", {"max_count": 5})
        await client.stop()
    """

    def __init__(self, command: list[str]) -> None:
        self.command = command
        self._process: Optional[asyncio.subprocess.Process] = None
        self._message_id = 1
        self._pending: Dict[int, asyncio.Future] = {}
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._stderr_tail = b""

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def start(self) -> dict:
        """Launch the MCP server subprocess and complete the JSON-RPC handshake."""
        self._process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,   # keep stderr separate
            limit=_MAX_LINE_BYTES,
        )
        # Drain stderr, or a chatty server fills the pipe and hangs.
        self._stderr_task = asyncio.ensure_future(self._drain_stderr())

        # Launch async reader task (never blocks the event loop)
        self._reader_task = asyncio.ensure_future(self._read_loop())

        try:
            # 1. Initialize handshake
            init_res = await self.send_request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "AjScaffold", "version": "2.0"},
            })

            # 2. Send initialized notification
            await self.send_notification("notifications/initialized", {})
        except BaseException:
            await self.stop()       # don't leave the process behind
            raise
        print(f"🔌 MCP Server Connected: {' '.join(self.command)}")
        return init_res

    async def stop(self) -> None:
        """Terminate the MCP server and clean up."""
        for task in (self._reader_task, self._stderr_task):
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if self._process:
            if self._process.returncode is None:
                try:
                    self._process.terminate()
                    await asyncio.wait_for(self._process.wait(), timeout=5)
                except ProcessLookupError:
                    pass
                except asyncio.TimeoutError:
                    self._process.kill()
                    await self._process.wait()
            self._process = None

    # ── I/O loop ──────────────────────────────────────────────────────────────

    async def _read_loop(self) -> None:
        """
        Async reader — replaces the daemon threading.Thread.
        Reads stdout line-by-line and resolves pending Futures.
        Never blocks the event loop.
        """
        try:
            while self._process and self._process.stdout:
                try:
                    line = await self._process.stdout.readline()
                except Exception:
                    break
                if not line:
                    break
                try:
                    data = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue   # ignore non-JSON output from the server
                # A message with "method" is the server's own request or
                # notification, whose id may equal one of ours.
                if not isinstance(data, dict) or "method" in data:
                    continue
                fut = self._pending.pop(data.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(data)
        finally:
            # No more replies can arrive: fail waiting callers now rather than
            # letting each one run into its timeout.
            detail = self._stderr_tail.decode("utf-8", errors="replace").strip()
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError(
                        "MCP server closed the connection" + (f": {detail}" if detail else ".")
                    ))
            self._pending.clear()

    async def _drain_stderr(self) -> None:
        """Read stderr continuously, keeping the last 2 KB for error messages."""
        while self._process and self._process.stderr:
            chunk = await self._process.stderr.read(4096)
            if not chunk:
                return
            self._stderr_tail = (self._stderr_tail + chunk)[-2048:]

    # ── Messaging ─────────────────────────────────────────────────────────────

    async def send_notification(self, method: str, params: dict) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        req = {"jsonrpc": "2.0", "method": method, "params": params}
        await self._write(json.dumps(req) + "\n")

    async def send_request(
        self, method: str, params: Optional[dict] = None, timeout: float = 15.0
    ) -> Any:
        """
        Send a JSON-RPC request and await the response.

        FIXED: time.sleep(0.05) busy-wait → asyncio Future + await asyncio.wait_for()
        """
        if self._reader_task is None or self._reader_task.done():
            raise ConnectionError("MCP server is not running.")
        msg_id = self._message_id       # no await in between, so this is atomic
        self._message_id += 1

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[msg_id] = fut

        req: dict = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            req["params"] = params
        try:
            await self._write(json.dumps(req) + "\n")
            # FIXED: replaced polling while loop with asyncio.wait_for()
            data = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"MCP request '{method}' timed out after {timeout}s.")
        finally:
            self._pending.pop(msg_id, None)

        if "error" in data:
            raise Exception(f"MCP Error: {data['error']}")
        return data.get("result", {})

    async def _write(self, text: str) -> None:
        """Write to the server stdin (non-blocking via asyncio transport)."""
        if self._process and self._process.stdin:
            self._process.stdin.write(text.encode())
            await self._process.stdin.drain()

    # ── Tool helpers ──────────────────────────────────────────────────────────

    async def list_tools(self) -> list:
        """Fetch available tools from the MCP server."""
        res = await self.send_request("tools/list")
        return res.get("tools", [])

    async def call_tool(self, name: str, arguments: dict) -> Any:
        """Execute a tool on the MCP server."""
        return await self.send_request("tools/call", {
            "name": name,
            "arguments": arguments,
        })


# ── Sync compatibility shim ────────────────────────────────────────────────────

class MCPClientSync:
    """
    Synchronous wrapper around MCPClient for non-async callers.

    The client runs on one shared background event loop. The subprocess and its
    reader task must stay on a single running loop between calls, and callers may
    be on any thread, including one that already has a running loop.
    """

    _loop: Optional[asyncio.AbstractEventLoop] = None
    _loop_lock = threading.Lock()

    def __init__(self, command: list[str]) -> None:
        self._client = MCPClient(command)

    @classmethod
    def _background_loop(cls) -> asyncio.AbstractEventLoop:
        with MCPClientSync._loop_lock:
            if MCPClientSync._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(target=loop.run_forever, name="mcp-client", daemon=True).start()
                MCPClientSync._loop = loop
            return MCPClientSync._loop

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._background_loop()).result()

    def start(self):
        return self._run(self._client.start())

    def stop(self):
        return self._run(self._client.stop())

    def list_tools(self):
        return self._run(self._client.list_tools())

    def call_tool(self, name: str, arguments: dict):
        return self._run(self._client.call_tool(name, arguments))

    def send_request(self, method: str, params=None, timeout=15):
        return self._run(self._client.send_request(method, params, timeout))

    def send_notification(self, method: str, params: dict):
        return self._run(self._client.send_notification(method, params))
