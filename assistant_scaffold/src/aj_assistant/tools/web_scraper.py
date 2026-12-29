"""
Web Scraper Tool
Fetches HTML from a URL and converts it to readable markdown/text entirely in the background.
Critical for BrowseComp and GDPval benchmarks.
"""

import urllib.request
import urllib.error
from html.parser import HTMLParser

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text = []
        self._hidden_depth = 0      # >0 while inside any ignored tag
        # <meta> is not listed: it has no end tag, so it would hide the rest.
        self.ignore_tags = {'script', 'style', 'head', 'title', 'noscript', 'nav', 'footer'}
        self.block_tags = {
            'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'div', 'br', 'li',
            'tr', 'td', 'th', 'section', 'article', 'pre', 'blockquote',
        }

    def handle_starttag(self, tag, attrs):
        if tag == 'body':
            self._hidden_depth = 0      # </head> is optional in HTML
        elif tag in self.ignore_tags:
            self._hidden_depth += 1
        elif tag in self.block_tags:
            self.text.append('\n')

    def handle_endtag(self, tag):
        if tag in self.ignore_tags:
            self._hidden_depth = max(0, self._hidden_depth - 1)
        elif tag in self.block_tags:
            self.text.append('\n')

    def handle_data(self, data):
        # Keep surrounding spaces; run() collapses whitespace at the end.
        if not self._hidden_depth:
            self.text.append(data)

class WebScraperTool:
    description = (
        "Fetches a URL in the background and returns its text content. "
        "Use this to read documentation, news, or articles without opening a UI browser."
    )

    def run(self, url: str) -> str:
        if not url.startswith("http"):
            url = "https://" + url

        try:
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'}
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                html = response.read().decode('utf-8', errors='ignore')
            
            extractor = TextExtractor()
            extractor.feed(html)
            
            text = " ".join("".join(extractor.text).split())
            
            # Truncate to save context window (roughly 4000 words max)
            if len(text) > 20000:
                text = text[:20000] + "\n\n...[Content truncated for length]..."
                
            return f"--- Content of {url} ---\n\n{text}"
            
        except urllib.error.URLError as e:
            return f"Error fetching URL: {e.reason}"
        except Exception as e:
            return f"Error: {str(e)}"
