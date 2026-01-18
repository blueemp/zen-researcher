"""CLI entry point for zen-researcher."""

import asyncio
import sys
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from ..agents.research import ResearchAgent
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
@click.pass_context
def research(ctx, query: str, steps: int, no_content: bool):
    """Execute a research query."""
    logger = get_logger("cli")
    verbose = ctx.obj.get("verbose", 0)

    async def run_research():
        with TraceContext("research", query=query):
            try:
                agent = ResearchAgent()

                logger.info("Starting research", query=query, max_steps=steps)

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


def main():
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
