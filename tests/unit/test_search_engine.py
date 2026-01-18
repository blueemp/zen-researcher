"""Unit tests for search engines."""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from zen_researcher.search.engine import (
    SearchResult,
    SearXNGEngine,
    WebSearch,
)


@pytest.fixture
def mock_httpx_client():
    """Mock httpx AsyncClient."""
    with patch("zen_researcher.search.engine.httpx.AsyncClient") as mock:
        client = AsyncMock()
        mock.return_value = client
        yield client


class TestSearchResult:
    """Test SearchResult class."""

    def test_search_result_creation(self):
        """Test creating a search result."""
        result = SearchResult(
            title="Test Title",
            url="https://example.com",
            snippet="Test snippet",
        )
        assert result.title == "Test Title"
        assert result.url == "https://example.com"
        assert result.snippet == "Test snippet"
        assert result.score == 0.0

    def test_search_result_with_content(self):
        """Test search result with content."""
        result = SearchResult(
            title="Title",
            url="https://example.com",
            snippet="Snippet",
            content="Full content here",
            score=8.5,
        )
        assert result.content == "Full content here"
        assert result.score == 8.5

    def test_search_result_with_metadata(self):
        """Test search result with metadata."""
        result = SearchResult(
            title="Title",
            url="https://example.com",
            snippet="Snippet",
            metadata={"engine": "google"},
        )
        assert result.metadata["engine"] == "google"


class TestSearXNGEngine:
    """Test SearXNG search engine."""

    @pytest.mark.asyncio
    async def test_search(self, mock_httpx_client):
        """Test search query."""
        mock_response = AsyncMock()
        mock_response.json = Mock(
            return_value={
                "results": [
                    {
                        "title": "Result 1",
                        "url": "https://example.com/1",
                        "content": "Snippet 1",
                        "score": 0.9,
                        "category": "general",
                    }
                ]
            }
        )
        mock_response.raise_for_status = Mock()
        mock_httpx_client.get = AsyncMock(return_value=mock_response)

        engine = SearXNGEngine(base_url="http://localhost:8888")
        results = await engine.search("test query")

        assert len(results) == 1
        assert results[0].title == "Result 1"
        assert results[0].url == "https://example.com/1"
        mock_httpx_client.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_empty_results(self, mock_httpx_client):
        """Test search with no results."""
        mock_response = AsyncMock()
        mock_response.json = Mock(return_value={"results": []})
        mock_response.raise_for_status = Mock()
        mock_httpx_client.get = AsyncMock(return_value=mock_response)

        engine = SearXNGEngine(base_url="http://localhost:8888")
        results = await engine.search("test query")

        assert len(results) == 0

    @pytest.mark.asyncio
    async def test_close(self, mock_httpx_client):
        """Test closing engine."""
        engine = SearXNGEngine(base_url="http://localhost:8888")
        await engine.close()
        mock_httpx_client.aclose.assert_called_once()


class TestWebSearch:
    """Test unified web search."""

    @patch("zen_researcher.search.engine.config")
    @patch("zen_researcher.search.engine.SearXNGEngine")
    def test_initialization_with_searxng(self, mock_searxng, mock_config):
        """Test initialization with SearXNG enabled."""
        mock_config.search.searxng_enabled = True
        mock_config.search.searxng_base_url = "http://localhost:8888"
        mock_config.search.searxng_timeout = 10
        mock_config.search.max_results = 10
        mock_config.search.firecrawl_enabled = False
        mock_config.search.firecrawl_api_key = None

        search = WebSearch()

        assert len(search.engines) == 1
        assert isinstance(search.engines[0], type(mock_searxng.return_value))

    @patch("zen_researcher.search.engine.config")
    def test_initialization_no_engines(self, mock_config):
        """Test initialization with no engines enabled."""
        mock_config.search.searxng_enabled = False
        mock_config.search.firecrawl_enabled = False

        with pytest.raises(ValueError, match="No search engines"):
            WebSearch()

    @pytest.mark.asyncio
    async def test_search_multiple_engines(self):
        """Test searching across multiple engines."""
        engine1 = AsyncMock()
        engine1.search = AsyncMock(
            return_value=[SearchResult(title="R1", url="url1", snippet="S1")]
        )
        engine1.fetch_content = AsyncMock(return_value="Content 1")
        engine1.close = AsyncMock()

        engine2 = AsyncMock()
        engine2.search = AsyncMock(
            return_value=[SearchResult(title="R2", url="url2", snippet="S2")]
        )
        engine2.fetch_content = AsyncMock(return_value="Content 2")
        engine2.close = AsyncMock()

        with patch("zen_researcher.search.engine.config") as mock_config:
            mock_config.search.max_results = 10

            search = WebSearch()
            search.engines = [engine1, engine2]

            results = await search.search("test", fetch_content=True)

            assert len(results) == 2
            assert results[0].url == "url1"
            assert results[1].url == "url2"

    @pytest.mark.asyncio
    async def test_search_deduplication(self):
        """Test duplicate URLs are removed."""
        engine = AsyncMock()
        engine.search = AsyncMock(
            return_value=[
                SearchResult(title="R1", url="url1", snippet="S1"),
                SearchResult(title="R2", url="url1", snippet="S2"),  # Duplicate
            ]
        )
        engine.fetch_content = AsyncMock()
        engine.close = AsyncMock()

        with patch("zen_researcher.search.engine.config") as mock_config:
            mock_config.search.max_results = 10

            search = WebSearch()
            search.engines = [engine]

            results = await search.search("test", fetch_content=False)

            assert len(results) == 1  # Duplicates removed

    @pytest.mark.asyncio
    async def test_close(self):
        """Test closing web search."""
        engine1 = AsyncMock()
        engine1.close = AsyncMock()
        engine2 = AsyncMock()
        engine2.close = AsyncMock()

        search = WebSearch()
        search.engines = [engine1, engine2]

        await search.close()

        engine1.close.assert_called_once()
        engine2.close.assert_called_once()
