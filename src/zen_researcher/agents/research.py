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
from ..workflows.todolist import TodoList, TodoItem, TodoStatus, TodoPriority


@dataclass
class ResearchStep:
    """A single step in the research workflow."""

    step_id: int
    query: str
    query_type: str
    results: List[SearchResult] = field(default_factory=list)
    reflection: Optional[str] = None
    deep_reflection: Optional[str] = None
    goals_achieved: Optional[List[str]] = None
    todolist: Optional[List[Dict[str, Any]]] = None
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


class DeepReflection:
    """Deep reflection on research step quality and effectiveness."""

    SYSTEM_PROMPT = """You are a research quality analyst. Analyze the research step and provide:
1. Quality assessment (excellent, good, fair, poor)
2. Gaps in information found
3. Suggestions for improvement
4. Whether to continue or pivot to different approach

Output format:
Quality: [assessment]
Gaps: [list of gaps]
Suggestions: [list of suggestions]
Action: [continue/pivot/complete]"""

    def __init__(self, llm_provider=None):
        self.llm = llm_provider or get_llm_provider()

    async def reflect(
        self,
        step: ResearchStep,
        output: ResearchOutput,
    ) -> str:
        """Perform deep reflection on research step."""
        # Build reflection prompt
        prompt_parts = [
            f"Research Step: {step.step_id}",
            f"Query: {step.query}",
            f"Query Type: {step.query_type}",
            f"Results Count: {len(step.results)}",
        ]

        if step.results:
            top_results = "\n".join(
                [f"- {r.title}: {r.snippet[:100]}..." for r in step.results[:3]]
            )
            prompt_parts.append(f"Top Results:\n{top_results}")

        prompt = "\n".join(prompt_parts)

        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=self.SYSTEM_PROMPT),
            LLMMessage(role=LLMMessageRole.USER, content=prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=500)
            return response
        except Exception:
            return "Reflection unavailable"


class GoalJudge:
    """Judge whether research goals have been achieved."""

    SYSTEM_PROMPT = """You are a research goal evaluator. Determine if the original research goal has been achieved.

Output format:
Achieved: [yes/no/partial]
Confidence: [0-100]
Missing: [list of missing information]
Quality: [high/medium/low]"""

    def __init__(self, llm_provider=None):
        self.llm = llm_provider or get_llm_provider()

    async def judge(
        self,
        original_query: str,
        final_answer: str,
        sources: List[str],
    ) -> Dict[str, Any]:
        """Judge if research goals have been achieved."""
        prompt_parts = [
            f"Original Query: {original_query}",
            f"Final Answer Length: {len(final_answer)} characters",
            f"Sources Found: {len(sources)}",
        ]

        if sources:
            top_sources = "\n".join([f"- {s}" for s in sources[:3]])
            prompt_parts.append(f"Top Sources:\n{top_sources}")

        prompt_parts.append(f"\nFinal Answer Preview:\n{final_answer[:500]}...")

        prompt = "\n".join(prompt_parts)

        messages = [
            LLMMessage(role=LLMMessageRole.SYSTEM, content=self.SYSTEM_PROMPT),
            LLMMessage(role=LLMMessageRole.USER, content=prompt),
        ]

        try:
            response = await self.llm.generate(messages, max_tokens=300)

            result = {
                "achieved": False,
                "confidence": 0,
                "missing": [],
                "quality": "low",
            }

            # Parse response
            lines = response.split("\n")
            for line in lines:
                line = line.strip()
                if line.lower().startswith("achieved:"):
                    result["achieved"] = "yes" in line.lower()
                elif line.lower().startswith("confidence:"):
                    try:
                        result["confidence"] = int(line.split(":")[1].strip())
                    except (ValueError, IndexError):
                        pass
                elif line.lower().startswith("missing:"):
                    missing_text = line.split(":", 1)[1].strip() if ":" in line else ""
                    result["missing"] = [m.strip() for m in missing_text.split(",") if m.strip()]
                elif line.lower().startswith("quality:"):
                    quality = line.split(":")[1].strip().lower()
                    if quality in ["high", "medium", "low"]:
                        result["quality"] = quality

            return result

        except Exception as e:
            return {
                "achieved": False,
                "confidence": 0,
                "missing": [],
                "quality": "low",
                "error": str(e),
            }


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
            pass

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
        self.reflector = DeepReflection(self.llm)
        self.goal_judge = GoalJudge(self.llm)
        self.todolist = TodoList()

    async def research(
        self,
        query: str,
        max_steps: int = 3,
        fetch_content: bool = True,
    ) -> ResearchOutput:
        """Execute research workflow."""
        output = ResearchOutput(original_query=query)

        self.todolist.add(f"Research: {query}", priority=TodoPriority.HIGH)

        rewritten_queries = await self.query_rewriter.rewrite_query(query)

        primary_results = await self.search.search(
            rewritten_queries["primary"],
            fetch_content=fetch_content,
        )

        primary_results = await self.reranker.rerank(primary_results, query)

        step1 = ResearchStep(
            step_id=1,
            query=rewritten_queries["primary"],
            query_type="rewritten",
            results=primary_results,
            todolist=self.todolist.to_dict(),
        )
        output.steps.append(step1)

        if len(output.steps) < max_steps:
            reflection = await self._reflect_and_plan(output)
            step1.reflection = reflection

            self.todolist.add(
                f"Reflection: {reflection[:50]}...",
                priority=TodoPriority.MEDIUM,
            )

            if "alt1" in rewritten_queries:
                alt_results = await self.search.search(
                    rewritten_queries["alt1"],
                    fetch_content=False,
                )
                step2 = ResearchStep(
                    step_id=2,
                    query=rewritten_queries["alt1"],
                    query_type="expanded",
                    results=alt_results[:3],
                    todolist=self.todolist.to_dict(),
                )
                output.steps.append(step2)

        output.final_answer = await self._synthesize_answer(output)

        goal_judgment = await self.goal_judge.judge(
            query,
            output.final_answer,
            output.sources_used,
        )

        primary_todo = self.todolist.items[0]
        if goal_judgment["achieved"]:
            primary_todo.mark_completed()
        else:
            for missing in goal_judgment.get("missing", []):
                self.todolist.add(
                    f"Research missing: {missing}",
                    priority=TodoPriority.HIGH,
                )

        if output.steps:
            output.steps[-1].goals_achieved = [query] if goal_judgment["achieved"] else []

        for step in output.steps:
            for result in step.results:
                if result.url not in output.sources_used:
                    output.sources_used.append(result.url)

        progress = self.todolist.get_progress()
        output.metadata = {
            "total_results": sum(len(s.results) for s in output.steps),
            "steps_completed": len(output.steps),
            "primary_query": rewritten_queries["primary"],
            "goal_achieved": goal_judgment["achieved"],
            "goal_confidence": goal_judgment.get("confidence", 0),
            "goal_quality": goal_judgment.get("quality", "unknown"),
            "todolist_progress": progress,
            "todolist_complete": self.todolist.is_complete(),
        }

        return output

    async def _reflect_and_plan(self, output: ResearchOutput) -> str:
        """Reflect on results and plan next steps."""
        last_step = output.steps[-1]
        if not last_step.results:
            return "No results found. Need to try different search terms."

        # Use DeepReflection for quality assessment
        reflection = await self.reflector.reflect(last_step, output)
        last_step.deep_reflection = reflection

        # Add todolist items based on reflection
        if "Continue" in reflection:
            self.todolist.add(
                "Continue research with additional sources",
                priority=TodoPriority.HIGH,
            )
        elif "Pivot" in reflection:
            self.todolist.add(
                "Pivot to different search approach",
                priority=TodoPriority.HIGH,
            )

        return reflection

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
