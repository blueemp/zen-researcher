"""CLI entry point for zen-researcher."""

import asyncio
import sys
import click
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from pathlib import Path
import json

from ..agents.research import ResearchAgent
from ..knowledge.base import KnowledgeBase, DocumentType
from ..workflows.todolist import TodoStatus
from ..utils.logging import setup_logging, get_logger, TraceContext


console = Console()


@click.group()
@click.option("--verbose", "-v", count=True, help="Increase verbosity")
@click.pass_context
def cli(ctx, verbose):
    """Zen Researcher - Deep research AI agent system."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose

    # Setup logging based on verbosity
    log_level = "INFO"
    if verbose == 1:
        log_level = "DEBUG"
    elif verbose >= 2:
        log_level = "TRACE"

    setup_logging(log_level=log_level)


@cli.command()
@click.argument("query")
@click.option("--steps", "-s", default=3, help="Maximum research steps", type=int)
@click.option("--no-content", is_flag=True, help="Don't fetch full content from URLs")
@click.option("--use-kb", is_flag=True, help="Use knowledge base for research")
@click.pass_context
def research(ctx, query: str, steps: int, no_content: bool, use_kb: bool):
    """Execute a research query."""
    logger = get_logger("cli")
    verbose = ctx.obj.get("verbose", 0)

    async def run_research():
        with TraceContext("research", query=query, use_kb=use_kb):
            try:
                from ..knowledge.base import KnowledgeBase

                kb_context = ""
                if use_kb:
                    kb = KnowledgeBase()
                    kb_results = await kb.search(query, top_k=5)

                    if kb_results:
                        logger.info("Found results in knowledge base", count=len(kb_results))

                        console.print()
                        console.print(
                            Panel(
                                f"[bold]Knowledge Base Results:[/bold] {len(kb_results)} matches",
                                title="Knowledge Base",
                            )
                        )

                        kb_context = "\n\nKnowledge Base Context:\n"
                        kb_context += "\n".join(
                            [
                                f"- {r.metadata.get('document_title', 'Unknown')}: {r.content[:150]}..."
                                for r in kb_results
                            ]
                        )

                agent = ResearchAgent()

                result = await agent.research(
                    query=query,
                    max_steps=steps,
                    fetch_content=not no_content,
                )

                # Display results
                console.print()
                console.print(
                    Panel(
                        f"[bold]Query:[/bold] {result.original_query}",
                        title="Research Complete",
                    )
                )
                console.print()

                # Executive summary
                console.print("[bold cyan]Executive Summary[/bold cyan]")
                console.print(result.final_answer)
                console.print()

                # Metadata
                if verbose >= 1:
                    console.print("[bold]Metadata[/bold]")
                    console.print(f"  Steps completed: {result.metadata['steps_completed']}")
                    console.print(f"  Total results: {result.metadata['total_results']}")
                    console.print(f"  Sources used: {len(result.sources_used)}")

                    # Goal achievement
                    if "goal_achieved" in result.metadata:
                        goal_status = (
                            "[bold green]Yes[/bold green]"
                            if result.metadata["goal_achieved"]
                            else "[bold red]No[/bold red]"
                        )
                        console.print(f"  Goal achieved: {goal_status}")
                        console.print(f"  Confidence: {result.metadata['goal_confidence']}%")
                        console.print(f"  Quality: {result.metadata['goal_quality']}")

                    # TodoList progress
                    if "todolist_progress" in result.metadata:
                        progress = result.metadata["todolist_progress"]
                        console.print(
                            f"  TodoList: {progress['completed']}/{progress['total']} ({progress['progress_percent']:.0f}%)"
                        )

                        if verbose >= 2 and "todolist_complete" in result.metadata:
                            console.print("[bold]Todo Items:[/bold]")
                            todo = agent.todolist
                            for item in todo.get_by_status(TodoStatus.PENDING)[:5]:
                                console.print(f"  [ ] {item.description}")
                            for item in todo.get_by_status(TodoStatus.IN_PROGRESS)[:5]:
                                console.print(f"  [→] {item.description}")
                            for item in todo.get_by_status(TodoStatus.COMPLETED)[:5]:
                                console.print(f"  [✓] {item.description}")
                    console.print()

                # Sources
                if verbose >= 2 and result.sources_used:
                    console.print("[bold]Sources[/bold]")
                    for i, url in enumerate(result.sources_used[:10], 1):
                        console.print(f"  {i}. {url}")
                    console.print()

                # Cleanup
                await agent.close()

                return 0

            except KeyboardInterrupt:
                logger.warning("Research interrupted by user")
                return 130
            except Exception as e:
                logger.error("Research failed", error=str(e), exc_info=True)
                console.print()
                console.print(
                    Panel(
                        f"[bold red]Error:[/bold red] {e}",
                        title="Research Failed",
                    )
                )
                return 1

    sys.exit(asyncio.run(run_research()))


@cli.command()
@click.pass_context
def test(ctx):
    """Test configuration and connectivity."""
    logger = get_logger("cli")

    async def run_test():
        from ..llm.provider import get_llm_provider
        from ..search.engine import WebSearch

        console.print("[bold]Testing Zen Researcher configuration...[/bold]")
        console.print()

        # Test LLM provider
        console.print("[cyan]Testing LLM provider...[/cyan]")
        try:
            llm = get_llm_provider()
            logger.info("LLM provider initialized", provider=llm.__class__.__name__)
            console.print(f"  ✓ LLM provider: {llm.__class__.__name__}")
            console.print(f"  ✓ Model: {llm.model}")
        except Exception as e:
            console.print(f"  ✗ Failed: {e}")
            return 1

        console.print()

        # Test search engine
        console.print("[cyan]Testing search engine...[/cyan]")
        try:
            search = WebSearch()
            logger.info("Search engines initialized", count=len(search.engines))
            console.print(f"  ✓ Search engines: {len(search.engines)}")
            for engine in search.engines:
                console.print(f"    - {engine.__class__.__name__}")
            await search.close()
        except Exception as e:
            console.print(f"  ✗ Failed: {e}")
            return 1

        console.print()
        console.print("[bold green]All tests passed![/bold green]")
        return 0

    sys.exit(asyncio.run(run_test()))


@cli.command()
@click.argument("file_path")
@click.option("--type", default="text", help="Document type (text, markdown, pdf, code)")
@click.pass_context
def index(ctx, file_path: str, type: str):
    """Index a document into the knowledge base."""
    logger = get_logger("cli")

    async def run_index():
        try:
            path = Path(file_path)
            if not path.exists():
                console.print(f"[bold red]Error: File not found: {file_path}[/bold red]")
                return 1

            # Read file content
            if path.suffix == ".md":
                doc_type = DocumentType.MARKDOWN
            elif path.suffix == ".pdf":
                doc_type = DocumentType.PDF
            elif path.suffix in [".py", ".js", ".ts", ".java", ".cpp", ".go"]:
                doc_type = DocumentType.CODE
            else:
                doc_type = DocumentType.TEXT

            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Index document
            kb = KnowledgeBase()
            doc = await kb.index_document(
                content=content,
                title=path.name,
                doc_type=doc_type,
                source=str(path),
            )

            console.print()
            console.print(
                Panel(
                    f"[bold green]Document indexed successfully![/bold green]\n"
                    f"ID: {doc.id}\n"
                    f"Title: {doc.title}\n"
                    f"Type: {doc.doc_type.value}\n"
                    f"Chunks: {len(doc.chunks)}",
                    title="Index Complete",
                )
            )
            return 0

        except Exception as e:
            logger.error("Index failed", error=str(e), exc_info=True)
            console.print()
            console.print(
                Panel(
                    f"[bold red]Error:[/bold red] {e}",
                    title="Index Failed",
                )
            )
            return 1

    sys.exit(asyncio.run(run_index()))


@cli.command()
@click.argument("query")
@click.option("--top-k", default=5, help="Number of results")
@click.pass_context
def search_kb(ctx, query: str, top_k: int):
    """Search the knowledge base."""
    logger = get_logger("cli")

    async def run_search_kb():
        try:
            kb = KnowledgeBase()
            results = await kb.search(query, top_k=top_k)

            console.print()
            console.print(Panel(f"Query: [bold]{query}[/bold]\nResults: {len(results)}"))

            if results:
                for i, chunk in enumerate(results, 1):
                    console.print()
                    console.print(f"[bold cyan]Result {i}:[/bold cyan]")
                    console.print(f"  Document: {chunk.metadata.get('document_title', 'Unknown')}")
                    console.print(f"  Content: {chunk.content[:200]}...")
            else:
                console.print("[yellow]No results found in knowledge base[/yellow]")

            return 0

        except Exception as e:
            logger.error("Search failed", error=str(e), exc_info=True)
            console.print(f"[bold red]Error:[/bold red] {e}")
            return 1

    sys.exit(asyncio.run(run_search_kb()))


@cli.command()
@click.pass_context
def kb_stats(ctx):
    """Show knowledge base statistics."""
    logger = get_logger("cli")

    async def run_kb_stats():
        try:
            kb = KnowledgeBase()
            stats = await kb.get_statistics()
            docs = await kb.list_documents()

            console.print()
            console.print("[bold cyan]Knowledge Base Statistics[/bold cyan]")
            console.print(f"  Total Documents: {stats['total_documents']}")
            console.print(f"  Total Chunks: {stats['total_chunks']}")
            console.print(f"  Document Types:")
            for doc_type, count in stats.get("document_types", {}).items():
                console.print(f"    - {doc_type}: {count}")

            console.print()
            console.print("[bold]Documents:[/bold]")
            for doc in docs[:10]:
                console.print(f"  - {doc.title} ({doc.doc_type.value})")

            if len(docs) > 10:
                console.print(f"  ... and {len(docs) - 10} more")

            return 0

        except Exception as e:
            logger.error("Failed to get statistics", error=str(e), exc_info=True)
            console.print(f"[bold red]Error:[/bold red] {e}")
            return 1

    sys.exit(asyncio.run(run_kb_stats()))


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
