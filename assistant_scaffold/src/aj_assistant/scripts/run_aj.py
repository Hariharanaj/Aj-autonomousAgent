"""
Aj CLI — Speed Optimized with Streaming
Tokens appear instantly; complex tasks can use the free Nemotron Ultra lane.
"""

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="aj",
        description="Aj — A fast, Claude-class coding and research assistant",
    )
    parser.add_argument("query", nargs="?", default="", help="Your question or task")
    parser.add_argument("--code", action="store_true", help="Force coding mode (deep free lane)")
    parser.add_argument("--research", action="store_true", help="Force research mode (deep free lane)")
    parser.add_argument("--design", action="store_true", help="Force design mode")
    parser.add_argument("--deep", action="store_true", help="Escalate to the Nemotron Ultra free lane")
    parser.add_argument("--no-stream", action="store_true", help="Wait for full response before displaying")
    parser.add_argument("--check", action="store_true", help="Check system status")
    parser.add_argument("--status", action="store_true", help="Show prompt sizes")
    parser.add_argument("--reset", action="store_true", help="Clear conversation memory")
    # Phase 4 flags
    parser.add_argument("--index", metavar="PATH", help="Index a project directory into Aj's knowledge bank")
    parser.add_argument("--memory", action="store_true", help="Show conversation history")
    parser.add_argument("--rag-search", metavar="QUERY", help="Test semantic search against indexed codebase")
    args = parser.parse_args()

    from aj_assistant.config import Settings
    from aj_assistant.agent.orchestrator import AgentOrchestrator
    from aj_assistant.llm.base import LLMError
    from aj_assistant.llm.router import ModelRouter
    from aj_assistant.retrieval.service import RetrievalService
    from aj_assistant.memory.manager import MemoryManager

    settings = Settings()

    # ── --index ──────────────────────────────────────────────────────────
    if args.index:
        svc = RetrievalService()
        console.print(Panel.fit(f"[bold cyan]Aj — Indexing Project[/bold cyan]"))
        console.print(f"  📂 Path : [cyan]{args.index}[/cyan]")
        console.print(f"  🗂  DB   : [dim]{svc.db_path}[/dim]")
        console.print()
        stats = svc.index_project(args.index, verbose=True)
        if "error" in stats:
            console.print(f"[red]Error: {stats['error']}[/red]")
        else:
            console.print()
            console.print(f"  ✅ Files indexed : [green]{stats['files_indexed']}[/green]")
            console.print(f"  ✅ Chunks stored : [green]{stats['chunks_added']}[/green]")
            console.print(f"  ⏭  Files skipped : [dim]{stats['files_skipped']}[/dim]")
            console.print(f"  🧠 Total in DB   : [cyan]{svc.count()}[/cyan] chunks")
            console.print()
            console.print("[bold green]Index complete! Aj now knows your codebase.[/bold green]")
        return

    # ── --rag-search ──────────────────────────────────────────────────
    if args.rag_search:
        svc = RetrievalService()
        console.print(Panel.fit("[bold cyan]Aj — Semantic Search[/bold cyan]"))
        results = svc.retrieve(args.rag_search)
        if not results:
            console.print("[yellow]No results. Have you indexed a project? Use: aj --index .[/yellow]")
        else:
            for i, r in enumerate(results, 1):
                console.print(f"\n[bold]Result {i}[/bold] (score: {r['rerank_score']}) — [cyan]{r['source']}[/cyan] lines {r['lines']}")
                console.print(Markdown(f"```{r['language']}\n{r['snippet'][:500]}\n```"))
        return

    # ── --memory ────────────────────────────────────────────────────────
    if args.memory:
        import asyncio
        async def _show_memory():
            async with await MemoryManager.create() as mem:
                history = await mem.get_history()
                console.print(Panel.fit("[bold cyan]Aj — Conversation Memory[/bold cyan]"))
                console.print(f"  {len(history)} messages in memory\n")
                for m in history[-10:]:
                    role_color = "green" if m["role"] == "user" else "cyan"
                    console.print(f"  [{role_color}]{m['role'].upper()}[/{role_color}]: {m['content'][:200]}")
        asyncio.run(_show_memory())
        return

    # ── --check ───────────────────────────────────────────────────────────
    if args.check:
        router = ModelRouter(settings)
        ollama_status = router.health_check()

        console.print(Panel.fit("[bold cyan]Aj — System Status[/bold cyan]"))
        console.print("\n[bold]🤖 Model Routing:[/bold]")
        console.print(f"  Provider: [cyan]{ollama_status['active_provider']}[/cyan]")
        for role, info in ollama_status["models"].items():
            console.print(f"  ✅ [bold]{role}[/bold]: {info['model']} ({info['provider']})")

        from aj_assistant.prompts.fast_prompt import get_fast_prompt
        console.print("\n[bold]⚡ Fast Prompt (default):[/bold]")
        for mode in ["coding", "research", "design"]:
            size = len(get_fast_prompt(mode))
            console.print(f"  ✅ [bold]{mode}[/bold]: {size:,} chars (~{size//4} tokens)")

        return

    # ── --status ──────────────────────────────────────────────────────────
    if args.status:
        from aj_assistant.prompts.fast_prompt import get_fast_prompt
        console.print(Panel.fit("[bold cyan]Aj — Prompt Status[/bold cyan]"))
        console.print("[bold]⚡ Fast mode (default):[/bold]")
        for mode in ["coding", "research", "design"]:
            size = len(get_fast_prompt(mode))
            console.print(f"  ✅ {mode}: {size:,} chars")
        return

    # ── Normal query ──────────────────────────────────────────────────────
    query = args.query
    if not query and args.reset:
        import asyncio
        async def _reset() -> None:
            async with await MemoryManager.create() as mem:
                await mem.clear_session()
        asyncio.run(_reset())
        console.print("[dim]🗑  Memory cleared.[/dim]")
        return
    if not query:
        console.print("[yellow]Usage:[/yellow]")
        console.print("  [cyan]aj \"Write a binary search\"[/cyan]              ← fast mode")
        console.print("  [cyan]aj \"Explain attention\" --research[/cyan]")
        console.print("  [cyan]aj \"Build login page\" --design[/cyan]")
        console.print("  [cyan]aj \"Complex refactor\" --deep[/cyan]           ← deep model")
        sys.exit(1)

    if args.code:
        mode = "coding"
    elif args.research:
        mode = "research"
    elif args.design:
        mode = "design"
    else:
        mode = "auto"

    orchestrator = AgentOrchestrator(settings=settings)

    prompt_label = "[yellow]deep[/yellow]" if args.deep else "[green]fast[/green]"
    console.print(Panel.fit(
        f"[bold green]Aj[/bold green] · mode: [cyan]{mode}[/cyan] · prompt: {prompt_label}"
    ))

    payload = {"query": query, "mode": mode, "deep": args.deep}

    async def _run_stream() -> str:
        """Use the same async stream and memory lifecycle as the API."""
        async with await MemoryManager.create() as memory:
            orchestrator._memory = memory
            if args.reset:
                await memory.clear_session()
                console.print("[dim]🗑  Memory cleared.[/dim]\n")
            full_response = ""
            async for token in orchestrator.stream_handle(payload):
                text = str(token)
                if not args.no_stream:
                    console.print(text, end="", markup=False)
                full_response += text
            return full_response

    try:
        import asyncio
        if args.no_stream:
            # Wait mode — show spinner, display the completed response.
            from rich.spinner import Spinner
            from rich.live import Live
            with Live(Spinner("dots", text="Thinking..."), refresh_per_second=10, console=console):
                response = asyncio.run(_run_stream())
            console.print(Markdown(response))
        else:
            # ⚡ Streaming mode — tokens appear instantly
            console.print()
            asyncio.run(_run_stream())
            console.print("\n")

    except LLMError as e:
        console.print(f"\n[red bold]AJ could not answer:[/red bold] {e}", markup=True)
        sys.exit(1)
    except ConnectionError as e:
        console.print("\n[red bold]Ollama not running![/red bold]")
        console.print("[yellow]Start Ollama:[/yellow] open /Applications/Ollama.app")
        console.print(f"[dim]{e}[/dim]")
        sys.exit(1)


if __name__ == "__main__":
    main()
