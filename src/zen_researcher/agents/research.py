"""Core research agent with query rewriting and workflow orchestration."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

from ..llm.provider import (
    get_llm_provider,
    LLMMessage,
    LLMMessageRole,
)
from ..search.engine import WebSearch, SearchResult


@dataclass
class ResearchStep:
    """A single step in the research workflow."""

    step_id: int
    query: str
    query_type: str  # "original", "rewritten", "expanded"
    results: List[SearchResult] = field(default_factory=list)
    reflection: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ResearchOutput:
    """Complete research output."""

    original_query: str
    steps: List[ResearchStep] = field(default_factory=list)
    final_answer: str = ""
    sources_used: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)


class QueryRewriter:
    """Query rewriting for better search results."""

    SYSTEM_PROMPT = """You are a search query optimization expert. Your task is to:
1. Rewrite the user's query to be more specific and effective for web search
2. Generate 2-3 alternative search queries that cover different aspects
3. Focus on clarity, specificity, and likely to return relevant results

Output format:
- Primary query: [best single query]
- Alternative 1: [first alternative]
- Alternative 2: [second optional alternative]

Rules:
- Keep queries concise (under 100 characters)
- Use technical terms when appropriate
- Remove unnecessary words
- Add context if missing"""

    def __init__(self, llm_provider=None):
        self.llm = llm_provider or get_llm_provider()

    async def rewrite_query(self, query: str) -> Dict[str, str]:
        """Rewrite query into optimized search queries."""
        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=self.SYSTEM_PROMPT),
            LLMMessage(role=LLMMessageRole.USER, content=f"Original query: {query}"),
        ]

        response = await self.llm.generate(messages)

        # Parse response to extract queries
        queries = {"original": query, "primary": query}

        lines = response.split("\n")
        for line in lines:
            line = line.strip()
            if line.lower().startswith("- primary query:"):
                queries["primary"] = line[16:].strip()
            elif line.lower().startswith("- alternative 1:"):
                queries["alt1"] = line[15:].strip()
            elif line.lower().startswith("- alternative 2:"):
                queries["alt2"] = line[15:].strip()

        # Fallback: if parsing failed, use variations
        if "primary" not in queries:
            queries["primary"] = query
            queries["alt1"] = f"{query} tutorial"
            queries["alt2"] = f"{query} guide"

        return queries


class ResultReRanker:
    """ReRank search results based on relevance."""

    SYSTEM_PROMPT = """You are a search result quality evaluator. Rate the relevance of search results to a query.

Rate each result on a scale of 0-10:
- 0-2: Irrelevant
- 3-5: Somewhat relevant
- 6-8: Relevant
- 9-10: Highly relevant

Output format (one line per result):
Result 1: [score] [brief justification]
Result 2: [score] [brief justification]
..."""

    def __init__(self, llm_provider=None):
        self.llm = llm_provider or get_llm_provider()

    async def rerank(
        self,
        results: List[SearchResult],
        query: str,
    ) -> List[SearchResult]:
        """ReRank results based on query relevance."""
        if not results:
            return results

        # Build prompt with result previews
        prompt = f"Query: {query}\n\nSearch results:\n"
        for i, result in enumerate(results[:5], 1):  # Limit to top 5 for efficiency
            prompt += f"{i}. {result.title}\n   {result.snippet}\n\n"

        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=self.SYSTEM_PROMPT),
            LLMMessage(role=LLMMessageRole.USER, content=prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=500)

            # Parse scores and update results
            lines = response.split("\n")
            score_map = {}
            for line in lines:
                line = line.strip()
                if line.lower().startswith("result"):
                    try:
                        parts = line.split(":")
                        result_num = int(parts[0].split()[1])
                        score_str = parts[1].split()[0]
                        score = float(score_str)
                        score_map[result_num] = score
                    except (ValueError, IndexError):
                        pass

            # Apply scores (default 5 if not scored)
            for i, result in enumerate(results[:5], 1):
                result.score = score_map.get(i, 5.0)

            # Sort by score
            results.sort(key=lambda x: x.score, reverse=True)

        except Exception:
            pass  # Fail gracefully, keep original order

        return results


class ResearchAgent:
    """Core research agent with workflow orchestration."""

    SYSTEM_PROMPT = """You are a thorough research analyst. Your task is to synthesize information from multiple sources to provide comprehensive, accurate answers.

Guidelines:
1. Synthesize information from all provided sources
2. Identify and resolve contradictions between sources
3. Cite sources using [source X] notation
4. Maintain objectivity and avoid speculation
5. Organize information logically with clear sections
6. Highlight areas where information is uncertain or missing

Output structure:
- Executive Summary (3-5 bullets)
- Detailed Analysis (multiple sections as needed)
- Key Insights
- Caveats and Limitations
- Sources Cited"""

    def __init__(self):
        self.llm = get_llm_provider()
        self.search = WebSearch()
        self.query_rewriter = QueryRewriter(self.llm)
        self.reranker = ResultReRanker(self.llm)

    async def research(
        self,
        query: str,
        max_steps: int = 3,
        fetch_content: bool = True,
    ) -> ResearchOutput:
        """Execute research workflow."""
        output = ResearchOutput(original_query=query)

        # Step 1: Query rewriting
        rewritten_queries = await self.query_rewriter.rewrite_query(query)

        # Step 2: Execute searches for primary query
        primary_results = await self.search.search(
            rewritten_queries["primary"],
            fetch_content=fetch_content,
        )

        # Step 3: ReRank results
        primary_results = await self.reranker.rerank(primary_results, query)

        step1 = ResearchStep(
            step_id=1,
            query=rewritten_queries["primary"],
            query_type="rewritten",
            results=primary_results,
        )
        output.steps.append(step1)

        # Step 4: Reflect and potentially expand search
        if len(output.steps) < max_steps:
            reflection = await self._reflect_and_plan(output)
            step1.reflection = reflection

            # Search for alternative queries if needed
            if "alt1" in rewritten_queries:
                alt_results = await self.search.search(
                    rewritten_queries["alt1"],
                    fetch_content=False,  # Lighter for alternatives
                )
                step2 = ResearchStep(
                    step_id=2,
                    query=rewritten_queries["alt1"],
                    query_type="expanded",
                    results=alt_results[:3],  # Keep top 3
                )
                output.steps.append(step2)

        # Step 5: Synthesize final answer
        output.final_answer = await self._synthesize_answer(output)

        # Collect sources
        for step in output.steps:
            for result in step.results:
                if result.url not in output.sources_used:
                    output.sources_used.append(result.url)

        # Add metadata
        output.metadata = {
            "total_results": sum(len(s.results) for s in output.steps),
            "steps_completed": len(output.steps),
            "primary_query": rewritten_queries["primary"],
        }

        return output

    async def _reflect_and_plan(self, output: ResearchOutput) -> str:
        """Reflect on results and plan next steps."""
        last_step = output.steps[-1]
        if not last_step.results:
            return "No results found. Need to try different search terms."

        # Simple heuristic for reflection
        num_results = len(last_step.results)
        avg_score = sum(r.score for r in last_step.results) / num_results

        if num_results < 5:
            return f"Only {num_results} results found. Consider expanding search terms."
        elif avg_score < 6:
            return "Results quality is low. Consider alternative phrasing."
        else:
            return f"Good quality results found ({num_results} results, avg score {avg_score:.1f})."

    async def _synthesize_answer(self, output: ResearchOutput) -> str:
        """Synthesize final answer from all results."""
        # Build context from all steps
        context_parts = []
        for i, step in enumerate(output.steps, 1):
            context_parts.append(f"## Search Step {i}: {step.query}")
            for j, result in enumerate(step.results, 1):
                content = result.content or result.snippet
                context_parts.append(f"\n[source {j}] {result.title}\n{content[:1000]}...")

        context = "\n".join(context_parts)

        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=self.SYSTEM_PROMPT),
            LLMMessage(
                role=LLMMessageRole.USER,
                content=f"Original Query: {output.original_query}\n\nResearch Context:\n{context}",
            ),
        ]

        answer = await self.llm.generate(messages, max_tokens=3000)
        return answer

    async def close(self):
        """Clean up resources."""
        await self.search.close()
        if hasattr(self.llm, "close"):
            await self.llm.close()
