"""
WebSearchTool — Free DuckDuckGo web search for Aj.
No API keys required. Aj uses this to look up docs, error messages, and recent library info.
"""

import json
import urllib.request
import urllib.parse
from dataclasses import dataclass, field
from typing import List


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str

    def __str__(self) -> str:
        return f"**{self.title}**\n{self.snippet}\n🔗 {self.url}"


@dataclass
class WebSearchOutput:
    success: bool
    query: str
    results: List[SearchResult] = field(default_factory=list)
    message: str = ""

    def __str__(self) -> str:
        if not self.success:
            return f"❌ Search failed: {self.message}"
        if not self.results:
            return f"No results found for: '{self.query}'"
        lines = [f"🔎 Top results for '{self.query}':\n"]
        for i, r in enumerate(self.results, 1):
            lines.append(f"{i}. {r}")
            lines.append("")
        return "\n".join(lines)


class WebSearchTool:
    """
    Searches the web using DuckDuckGo Instant Answer API (100% free, no key).
    Aj uses this to look up documentation, find error solutions, and get latest info.
    """

    name = "web_search"
    description = (
        "Searches the internet via DuckDuckGo and returns top results. "
        "Use this to look up Python docs, error messages, latest library releases, "
        "or any information that is not in the training data."
    )

    _DDG_URL = "https://api.duckduckgo.com/"

    def run(self, query: str, max_results: int = 5) -> WebSearchOutput:
        """
        Perform a DuckDuckGo search and return structured results.

        Args:
            query: The search query (e.g. "Python asyncio tutorial", "fix React 404 on refresh").
            max_results: Maximum number of results to return.
        """
        try:
            params = urllib.parse.urlencode({
                "q": query,
                "format": "json",
                "no_html": "1",
                "no_redirect": "1",
                "skip_disambig": "1",
            })
            url = f"{self._DDG_URL}?{params}"
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Aj-Assistant/1.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results: List[SearchResult] = []

            # Instant Answer (abstract)
            if data.get("AbstractText") and data.get("AbstractURL"):
                results.append(SearchResult(
                    title=data.get("Heading", query),
                    url=data["AbstractURL"],
                    snippet=data["AbstractText"][:300],
                ))

            # Related Topics
            for topic in data.get("RelatedTopics", []):
                if len(results) >= max_results:
                    break
                if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                    results.append(SearchResult(
                        title=topic.get("Text", "")[:80],
                        url=topic["FirstURL"],
                        snippet=topic.get("Text", "")[:300],
                    ))

            # Results section
            for item in data.get("Results", []):
                if len(results) >= max_results:
                    break
                if item.get("Text") and item.get("FirstURL"):
                    results.append(SearchResult(
                        title=item.get("Text", "")[:80],
                        url=item["FirstURL"],
                        snippet=item.get("Text", "")[:300],
                    ))

            return WebSearchOutput(
                success=True,
                query=query,
                results=results[:max_results],
            )

        except Exception as e:
            return WebSearchOutput(success=False, query=query, message=str(e))
