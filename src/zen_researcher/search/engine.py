"""Web search adapters for SearXNG and Firecrawl."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from ..config.settings import config


class SearchEngineType(Enum):
    """Supported search engines."""

    SEARXNG = "searxng"
    FIRECRAWL = "firecrawl"


@dataclass
class SearchResult:
    """A single search result."""

    title: str
    url: str
    snippet: str
    content: Optional[str] = None
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class SearchEngine(ABC):
    """Abstract base class for search engines."""

    def __init__(self, max_results: int, timeout: int):
        self.max_results = max_results
        self.timeout = timeout

    @abstractmethod
    async def search(self, query: str) -> List[SearchResult]:
        """Execute search query."""
        pass

    @abstractmethod
    async def fetch_content(self, url: str) -> Optional[str]:
        """Fetch full content from URL."""
        pass

    async def close(self):
        """Close search engine resources."""
        pass


class SearXNGEngine(SearchEngine):
    """SearXNG search engine adapter."""

    def __init__(
        self,
        base_url: str,
        max_results: int = 10,
        timeout: int = 10,
    ):
        super().__init__(max_results, timeout)
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=timeout)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def search(self, query: str) -> List[SearchResult]:
        """Search using SearXNG API."""
        response = await self.client.get(
            "/search",
            params={
                "q": query,
                "format": "json",
                "engines": "google,bing,duckduckgo,wikipedia",
                "results": self.max_results,
            },
        )
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("results", []):
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                    score=item.get("score", 0.0),
                    metadata={"engine": "searxng", "category": item.get("category")},
                )
            )

        return results

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=5))
    async def fetch_content(self, url: str) -> Optional[str]:
        """Fetch and extract text content from URL."""
        try:
            response = await self.client.get(url, follow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "lxml")

            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()

            # Get text
            text = soup.get_text()

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = "\n".join(chunk for chunk in chunks if chunk)

            return text[:5000]  # Limit content size

        except Exception as e:
            return None

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()


class FirecrawlEngine(SearchEngine):
    """Firecrawl search engine adapter."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        max_results: int = 10,
        timeout: int = 30,
    ):
        super().__init__(max_results, timeout)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def search(self, query: str) -> List[SearchResult]:
        """Search using Firecrawl API."""
        # Firecrawl doesn't have native search, so we use web search via endpoint
        # Note: This is a simplified implementation - actual Firecrawl usage may vary
        response = await self.client.post(
            "/v1/search",
            json={
                "query": query,
                "limit": self.max_results,
            },
        )
        response.raise_for_status()
        data = response.json()

        results = []
        for item in data.get("data", []):
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                    content=item.get("markdown"),
                    score=item.get("score", 0.0),
                    metadata={"engine": "firecrawl"},
                )
            )

        return results

    async def fetch_content(self, url: str) -> Optional[str]:
        """Scrape content using Firecrawl."""
        try:
            response = await self.client.post(
                "/v1/scrape",
                json={
                    "url": url,
                    "formats": ["markdown"],
                },
            )
            response.raise_for_status()
            data = response.json()
            return data.get("data", {}).get("markdown")
        except Exception:
            return None

    async def close(self):
        """Close HTTP client."""
        await self.client.aclose()


class WebSearch:
    """Unified web search interface."""

    def __init__(self):
        self.engines: List[SearchEngine] = []
        self._init_engines()

    def _init_engines(self):
        """Initialize available search engines."""
        search_config = config.search

        if search_config.searxng_enabled:
            self.engines.append(
                SearXNGEngine(
                    base_url=search_config.searxng_base_url,
                    max_results=search_config.max_results,
                    timeout=search_config.searxng_timeout,
                )
            )

        if search_config.firecrawl_enabled and search_config.firecrawl_api_key:
            self.engines.append(
                FirecrawlEngine(
                    api_key=search_config.firecrawl_api_key,
                    base_url=search_config.firecrawl_base_url,
                    max_results=search_config.max_results,
                    timeout=search_config.firecrawl_timeout,
                )
            )

        if not self.engines:
            raise ValueError("No search engines configured")

    async def search(
        self,
        query: str,
        fetch_content: bool = True,
    ) -> List[SearchResult]:
        """Execute search across all engines and merge results."""
        all_results = []

        for engine in self.engines:
            try:
                results = await engine.search(query)
                all_results.extend(results)
            except Exception as e:
                continue  # Fail gracefully for individual engines

        # Deduplicate by URL
        seen_urls = set()
        unique_results = []
        for result in all_results:
            if result.url not in seen_urls:
                seen_urls.add(result.url)
                unique_results.append(result)

        # Sort by score and limit results
        unique_results.sort(key=lambda x: x.score, reverse=True)
        unique_results = unique_results[: config.search.max_results]

        # Fetch content for top results if requested
        if fetch_content:
            for result in unique_results[:5]:  # Top 5 only
                if result.content is None:
                    try:
                        for engine in self.engines:
                            content = await engine.fetch_content(result.url)
                            if content:
                                result.content = content
                                break
                    except Exception:
                        pass

        return unique_results

    async def close(self):
        """Close all search engine clients."""
        for engine in self.engines:
            await engine.close()
