import io
import shutil
import textwrap
from pathlib import Path
from typing import Annotated

import typer
from openai import OpenAIError
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rule_proof import __version__
from rule_proof.ingest.chunking import DEFAULT_CHUNK_SIZE
from rule_proof.ingest.pipeline import ingest_pdf
from rule_proof.llm import LLM, answer_question
from rule_proof.query import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_NEIGHBOR_HITS,
    SearchHit,
    query_chunks,
)
from rule_proof.store import DEFAULT_DB_PATH

app = typer.Typer(add_completion=False)


@app.callback(invoke_without_command=True)
def cli(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    """Rulebook-grounded clip review."""
    if version:
        typer.echo(f"rule-proof {__version__}")
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@app.command()
def ingest(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    db: Annotated[Path, typer.Option(help="LanceDB directory.")] = DEFAULT_DB_PATH,
    chunk_size: Annotated[int, typer.Option(help="Maximum tokens per chunk.")] = DEFAULT_CHUNK_SIZE,
) -> None:
    """Ingest a PDF into the local LanceDB store."""
    count = ingest_pdf(pdf, db_path=db, chunk_size=chunk_size)
    typer.echo(f"Ingested {count} chunks into {db}")


def _terminal_width() -> int:
    width = shutil.get_terminal_size((100, 24)).columns
    return max(60, min(width, 100))


def _format_text(text: str, width: int) -> str:
    paragraphs: list[str] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line:
            current.append(line)
        elif current:
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(textwrap.fill(paragraph, width=width) for paragraph in paragraphs)


def _page_range(hit: SearchHit) -> str:
    if hit.page_start == hit.page_end:
        return str(hit.page_start)
    return f"{hit.page_start}-{hit.page_end}"


def _render_results(hits: list[SearchHit], width: int) -> str:
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, force_terminal=False, color_system=None)
    table = Table(title=f"Context ({len(hits)} chunks)", box=box.ROUNDED)
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("Chunk ID", style="bold", overflow="fold")
    table.add_column("Source", overflow="fold")
    table.add_column("Pages", justify="center", no_wrap=True)
    table.add_column("Relevance", justify="right", no_wrap=True)
    for index, hit in enumerate(hits, start=1):
        relevance = "neighbor" if hit.is_neighbor else f"{hit.relevance_score:.4f}"
        table.add_row(
            str(index),
            hit.chunk_id,
            hit.source_file,
            _page_range(hit),
            relevance,
        )
    console.print(table)
    for index, hit in enumerate(hits, start=1):
        marker = " [neighbor]" if hit.is_neighbor else ""
        console.print()
        console.print(
            f"[bold cyan]{index}. {escape(hit.chunk_id)}[/] "
            f"[dim]({escape(hit.source_file)}){escape(marker)}[/]"
        )
        console.print(_format_text(hit.text, width))
    return buffer.getvalue()


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Query text.")],
    db: Annotated[Path, typer.Option(help="LanceDB directory.")] = DEFAULT_DB_PATH,
    limit: Annotated[int, typer.Option(help="Maximum number of results.")] = 5,
    candidates: Annotated[
        int,
        typer.Option(help="Number of hybrid-search candidates to rerank."),
    ] = DEFAULT_CANDIDATE_LIMIT,
    neighbor_hits: Annotated[
        int,
        typer.Option(help="Top-ranked hits to expand with adjacent chunks."),
    ] = DEFAULT_NEIGHBOR_HITS,
) -> None:
    """Search the local LanceDB store for matching chunks."""
    hits = query_chunks(
        text,
        db_path=db,
        limit=limit,
        candidate_limit=candidates,
        neighbor_hits=neighbor_hits,
    )
    if not hits:
        typer.echo("No results.")
        return
    typer.echo(_render_results(hits, _terminal_width()), nl=False)


@app.command()
def ask(
    text: Annotated[str, typer.Argument(help="Question to answer from the rulebook.")],
    db: Annotated[Path, typer.Option(help="LanceDB directory.")] = DEFAULT_DB_PATH,
    limit: Annotated[int, typer.Option(help="Maximum number of reranked results.")] = 5,
    candidates: Annotated[
        int,
        typer.Option(help="Number of hybrid-search candidates to rerank."),
    ] = DEFAULT_CANDIDATE_LIMIT,
    neighbor_hits: Annotated[
        int,
        typer.Option(help="Top-ranked hits to expand with adjacent chunks."),
    ] = DEFAULT_NEIGHBOR_HITS,
) -> None:
    """Answer a question using retrieved rulebook context and an LLM."""
    try:
        llm = LLM.load()
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    hits = query_chunks(
        text,
        db_path=db,
        limit=limit,
        candidate_limit=candidates,
        neighbor_hits=neighbor_hits,
    )
    if not hits:
        typer.echo("No results.")
        raise typer.Exit(code=1)
    try:
        answer = answer_question(text, hits, llm=llm)
    except (OpenAIError, RuntimeError) as exc:
        typer.echo(f"LLM error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(answer)


def main() -> None:
    """Run the rule-proof CLI."""
    app()
