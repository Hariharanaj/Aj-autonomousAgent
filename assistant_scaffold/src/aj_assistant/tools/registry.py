"""
ToolRegistry — The "utility belt" for Aj.
Holds all tools and exposes them as a single interface for the orchestrator.
"""

from aj_assistant.tools.bash_tool import BashTool
from aj_assistant.tools.file_tools import FileReadTool, FileWriteTool, FileEditTool, ListDirTool
from aj_assistant.tools.grep_tool import GrepTool
from aj_assistant.tools.web_search_tool import WebSearchTool
from aj_assistant.tools.python_repl import PythonREPLTool
from aj_assistant.tools.web_scraper import WebScraperTool


MAX_RESULT_CHARS = 12_000


def _bounded_result(value: object) -> str:
    text = str(value)
    if len(text) <= MAX_RESULT_CHARS:
        return text
    omitted = len(text) - MAX_RESULT_CHARS
    return text[:MAX_RESULT_CHARS] + f"\n[… truncated {omitted:,} chars …]"

class ToolRegistry:
    """
    Central registry of all tools available to Aj.
    The orchestrator calls this to execute any tool by name.
    """

    def __init__(self, cwd: str = ".") -> None:
        self.bash      = BashTool(cwd=cwd)
        self.file_read = FileReadTool()
        self.file_write= FileWriteTool()
        self.file_edit = FileEditTool()
        self.list_dir  = ListDirTool()
        self.grep      = GrepTool()
        self.web_search= WebSearchTool()
        self.python_repl = PythonREPLTool()
        self.web_scrape = WebScraperTool()

        self._tools = {
            "bash":        self.bash,
            "file_read":   self.file_read,
            "file_write":  self.file_write,
            "file_edit":   self.file_edit,
            "list_dir":    self.list_dir,
            "grep":        self.grep,
            "web_search":  self.web_search,
            "python_repl": self.python_repl,
            "web_scrape":  self.web_scrape,
        }
        self.mcp_clients = {}

    def run(self, tool_name: str, **kwargs) -> str:
        """
        Execute a tool by name with given keyword arguments.
        Returns a human-readable string result for injection into Aj's context.
        """
        if tool_name in self._tools:
            try:
                return _bounded_result(self._tools[tool_name].run(**kwargs))
            except Exception as exc:
                return f"Error: tool '{tool_name}' failed safely: {exc}"
        
        # Check MCP tools
        if tool_name.startswith("mcp__"):
            parts = tool_name.split("__", 2)
            if len(parts) != 3:
                return f"Error: malformed MCP tool name '{tool_name}'."
            _, server_name, mcp_tool_name = parts
            if server_name in self.mcp_clients:
                try:
                    result = self.mcp_clients[server_name].call_tool(mcp_tool_name, kwargs)
                    
                    # Parse MCP content array
                    output = ""
                    if "content" in result:
                        for item in result["content"]:
                            if item.get("type") == "text":
                                output += item.get("text", "") + "\n"
                    
                    if result.get("isError"):
                        return _bounded_result(f"[MCP Error] {output}")
                    return _bounded_result(output or "[MCP Done]")
                except Exception as e:
                    return f"[MCP Exception] {str(e)}"

        return f"❌ Unknown tool: '{tool_name}'. Available: {self.tool_names()}"

    def start_mcp_server(self, name: str, command: list[str]) -> str:
        """Start a new MCP server and register its tools."""
        from aj_assistant.tools.mcp_client import MCPClient
        try:
            client = MCPClient(command)
            client.start()
            self.mcp_clients[name] = client
            tools = client.list_tools()
            tool_names = [t['name'] for t in tools]
            return f"Started MCP server '{name}'. Available tools: {', '.join(tool_names)}"
        except Exception as e:
            return f"Failed to start MCP server '{name}': {str(e)}"

    def list_tools(self) -> dict:
        """Return all tool names and their descriptions."""
        all_tools = {name: tool.description for name, tool in self._tools.items()}
        for server_name, client in self.mcp_clients.items():
            for tool in client.list_tools():
                all_tools[f"mcp__{server_name}__{tool['name']}"] = tool.get('description', 'MCP Tool')
        return all_tools

    def tool_names(self) -> list:
        return list(self._tools.keys())
