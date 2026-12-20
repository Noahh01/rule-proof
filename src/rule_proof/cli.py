from pathlib import Path
from typing import Annotated

import typer

from rule_proof import __version__
from rule_proof.ingest.chunking import DEFAULT_CHUNK_SIZE
from rule_proof.ingest.pipeline import ingest_pdf
from rule_proof.query import query_chunks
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


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Query text.")],
    db: Annotated[Path, typer.Option(help="LanceDB directory.")] = DEFAULT_DB_PATH,
    limit: Annotated[int, typer.Option(help="Maximum number of results.")] = 5,
) -> None:
    """Search the local LanceDB store for matching chunks."""
    hits = query_chunks(text, db_path=db, limit=limit)
    if not hits:
        typer.echo("No results.")
        return
    for hit in hits:
        pages = (
            f"p. {hit.page_start}"
            if hit.page_start == hit.page_end
            else f"pp. {hit.page_start}-{hit.page_end}"
        )
        typer.echo(
            f"{hit.chunk_id} ({hit.source_file}, {pages}) relevance={hit.relevance_score:.4f}"
        )
        typer.echo(hit.text)
        typer.echo()


def main() -> None:
    """Run the rule-proof CLI."""
    app()
