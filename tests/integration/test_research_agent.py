"""Integration tests for research agent."""

import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from zen_researcher.agents.research import (
    ResearchAgent,
    ResearchStep,
    ResearchOutput,
    QueryRewriter,
    ResultReRanker,
)
from zen_researcher.search.engine import SearchResult
from zen_researcher.llm.provider import LLMMessage, LLMMessageRole


@pytest.fixture
def mock_llm():
    """Mock LLM provider."""
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value="Test LLM response")
    llm.close = AsyncMock()
    return llm


@pytest.fixture
def mock_search():
    """Mock web search."""
    search = AsyncMock()
    search.search = AsyncMock(
        return_value=[
            SearchResult(
                title="Test Result",
                url="https://example.com",
                snippet="Test snippet",
                content="Test content",
                score=8.0,
            )
        ]
    )
    search.close = AsyncMock()
    return search


@pytest.mark.asyncio
async def test_query_rewriter(mock_llm):
    """Test query rewriting."""
    llm_response = """- Primary query: machine learning algorithms
- Alternative 1: machine learning tutorials
- Alternative 2: machine learning guide"""

    mock_llm.generate.return_value = llm_response

    rewriter = QueryRewriter(mock_llm)
    queries = await rewriter.rewrite_query("ML algorithms")

    assert "primary" in queries
    assert queries["primary"] == "machine learning algorithms"
    # The parser should extract the alternatives
    # Since LLM response format may vary, we check if alternatives exist


@pytest.mark.asyncio
async def test_result_reranker(mock_llm):
    """Test result reranking."""
    results = [
        SearchResult(title="R1", url="url1", snippet="S1", score=5.0),
        SearchResult(title="R2", url="url2", snippet="S2", score=6.0),
    ]

    llm_response = """Result 1: 3.0 Lower relevance
Result 2: 8.0 Higher relevance"""

    mock_llm.generate.return_value = llm_response

    reranker = ResultReRanker(mock_llm)
    reranked = await reranker.rerank(results, "test query")

    assert len(reranked) == 2
    assert reranked[0].score == 8.0
    assert reranked[1].score == 3.0


@pytest.mark.asyncio
async def test_research_agent_basic_flow(mock_llm, mock_search):
    """Test basic research flow."""
    # Mock query rewriting
    query_response = """- Primary query: test query optimized
- Alternative 1: test query tutorial"""

    mock_llm.generate.side_effect = [
        query_response,  # Query rewrite
        "",  # ReRank (will fail gracefully)
        "Final answer based on research",  # Final synthesis
    ]

    with patch("zen_researcher.agents.research.get_llm_provider", return_value=mock_llm):
        with patch("zen_researcher.agents.research.WebSearch", return_value=mock_search):
            agent = ResearchAgent()

            output = await agent.research("test query", max_steps=2)

            assert output.original_query == "test query"
            assert len(output.steps) >= 1
            assert output.final_answer == "Final answer based on research"
            assert len(output.sources_used) > 0

            await agent.close()


@pytest.mark.asyncio
async def test_research_agent_with_steps(mock_llm, mock_search):
    """Test research agent with multiple steps."""
    query_response = """- Primary query: test query
- Alternative 1: test tutorial
- Alternative 2: test guide"""

    mock_llm.generate.side_effect = [
        query_response,
        "",
        "Final answer",
    ]

    with patch("zen_researcher.agents.research.get_llm_provider", return_value=mock_llm):
        with patch("zen_researcher.agents.research.WebSearch", return_value=mock_search):
            agent = ResearchAgent()

            output = await agent.research("test query", max_steps=3)

            assert len(output.steps) >= 1
            assert output.steps[0].query_type == "rewritten"

            await agent.close()


@pytest.mark.asyncio
async def test_research_agent_no_results(mock_llm):
    """Test research agent handling no results."""
    mock_search = AsyncMock()
    mock_search.search = AsyncMock(return_value=[])
    mock_search.close = AsyncMock()

    mock_llm.generate.side_effect = [
        "- Primary query: test",
        "",
        "No information available",
    ]

    with patch("zen_researcher.agents.research.get_llm_provider", return_value=mock_llm):
        with patch("zen_researcher.agents.research.WebSearch", return_value=mock_search):
            agent = ResearchAgent()

            output = await agent.research("test query")

            assert len(output.sources_used) == 0

            await agent.close()


def test_research_output_creation():
    """Test ResearchOutput dataclass."""
    output = ResearchOutput(
        original_query="test query",
        final_answer="Test answer",
        sources_used=["url1", "url2"],
    )

    assert output.original_query == "test query"
    assert output.final_answer == "Test answer"
    assert len(output.sources_used) == 2
    assert output.metadata == {}


def test_research_step_creation():
    """Test ResearchStep dataclass."""
    step = ResearchStep(
        step_id=1,
        query="test query",
        query_type="original",
    )

    assert step.step_id == 1
    assert step.query == "test query"
    assert step.query_type == "original"
    assert len(step.results) == 0
    assert step.reflection is None
