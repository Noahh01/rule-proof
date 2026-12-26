import io
import shutil
import tempfile
import textwrap
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated

import typer
from openai import OpenAIError
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from rule_proof import __version__
from rule_proof.eval import (
    RELATED_GRADE,
    CaseResult,
    CaseScore,
    EvalReport,
    bootstrap_ndcg_delta_ci,
    load_eval_cases,
    run_eval,
    summarize,
)
from rule_proof.ingest.pipeline import ingest_pdf
from rule_proof.retrieval.query import SearchHit
from rule_proof.retrieval.service import NoRulebookResultsError, RetrievalService
from rule_proof.services.video_processor import VideoProcessingError, select_major_frames
from rule_proof.settings import Settings
from rule_proof.workflows import ClipReviewService

app = typer.Typer(add_completion=False)


def _settings(**sections: dict[str, object]) -> Settings:
    """Build settings with non-None CLI section overrides."""
    overrides = {
        name: {key: value for key, value in values.items() if value is not None}
        for name, values in sections.items()
    }
    return Settings(**{name: values for name, values in overrides.items() if values})


@app.callback(invoke_without_command=True)
def cli(
    ctx: typer.Context,
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    """Rulebook-grounded clip review.

    Args:
        ctx: Typer command context.
        version: Whether to print the version and exit.
    """
    if version:
        typer.echo(f"rule-proof {__version__}")
        raise typer.Exit
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@app.command()
def ingest(
    pdf: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    db: Annotated[Path | None, typer.Option(help="LanceDB directory.")] = None,
    chunk_size: Annotated[int | None, typer.Option(help="Maximum tokens per chunk.")] = None,
    title: Annotated[str | None, typer.Option(help="Human-readable document title.")] = None,
) -> None:
    """Ingest a PDF into the local LanceDB store.

    Args:
        pdf: Source PDF path.
        db: LanceDB directory.
        chunk_size: Maximum tokens per chunk.
        title: Human-readable document title.
    """
    config = _settings(
        retrieval={"db_path": db},
        ingest={"chunk_size": chunk_size},
    )
    count = ingest_pdf(pdf, config, title=title)
    typer.echo(f"Ingested {count} chunks into {config.retrieval.db_path}")


def _terminal_width() -> int:
    """Return the terminal width clamped to 60-100 columns."""
    width = shutil.get_terminal_size((100, 24)).columns
    return max(60, min(width, 100))


def _format_text(text: str, width: int) -> str:
    """Join wrapped lines and wrap paragraphs to a terminal width.

    Args:
        text: Raw chunk text.
        width: Maximum line width.

    Returns:
        Formatted text with blank lines between paragraphs.
    """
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
    """Format a hit's page span as a compact range.

    Args:
        hit: Search hit with page metadata.

    Returns:
        Page number or range string.
    """
    if hit.page_start == hit.page_end:
        return str(hit.page_start)
    return f"{hit.page_start}-{hit.page_end}"


def _render_results(hits: list[SearchHit], width: int) -> str:
    """Render retrieved chunks as a table plus formatted chunk text.

    Args:
        hits: Retrieved search hits.
        width: Output width in columns.

    Returns:
        Rendered plain-text report.
    """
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
            str(hit.chunk_id),
            hit.source_file,
            _page_range(hit),
            relevance,
        )
    console.print(table)
    for index, hit in enumerate(hits, start=1):
        marker = " [neighbor]" if hit.is_neighbor else ""
        console.print()
        console.print(
            f"[bold cyan]{index}. {hit.chunk_id}[/] "
            f"[dim]({escape(hit.source_file)}){escape(marker)}[/]"
        )
        console.print(_format_text(hit.text, width))
    return buffer.getvalue()


def _hit_page_label(hit: SearchHit) -> str:
    """Format a hit's page span with ``p.``/``pp.`` prefixes.

    Args:
        hit: Search hit with page metadata.

    Returns:
        Page label for eval output.
    """
    if hit.page_start == hit.page_end:
        return f"p. {hit.page_start}"
    return f"pp. {hit.page_start}-{hit.page_end}"


def _eval_status(result: CaseResult) -> str:
    """Render a compact eval score and first-relevant-hit status.

    Args:
        result: Scored eval case result.

    Returns:
        nDCG and hit/miss status text.
    """
    score = result.score
    if not result.hits:
        return "0.00\nmiss (no hits)"
    rank = score.first_relevant_rank
    if rank is not None:
        suffix = " rel" if score.first_relevant_grade == RELATED_GRADE else ""
        return f"{score.ndcg:.2f}\n#{rank} {_hit_page_label(result.hits[rank - 1])}{suffix}"
    return f"{score.ndcg:.2f}\nmiss {_hit_page_label(result.hits[0])}"


def _winner(hybrid: CaseScore, rerank: CaseScore) -> str:
    """Pick the better retrieval stage for one case.

    Args:
        hybrid: Hybrid-retrieval score.
        rerank: Reranked score.

    Returns:
        ``Hybrid``, ``Rerank``, or ``Tie``.
    """
    hybrid_key = (hybrid.ndcg, hybrid.recall, hybrid.mrr)
    rerank_key = (rerank.ndcg, rerank.recall, rerank.mrr)
    if hybrid_key > rerank_key:
        return "Hybrid"
    if rerank_key > hybrid_key:
        return "Rerank"
    return "Tie"


def _pages_cell(result: CaseResult) -> str:
    """Format expected and related pages for the eval table.

    Args:
        result: Scored eval case result.

    Returns:
        Pages cell text.
    """
    pages = ", ".join(str(page) for page in result.case.expected_pages)
    if result.case.related_pages:
        related = ", ".join(str(page) for page in result.case.related_pages)
        pages = f"{pages}\n[dim]related {related}[/]"
    return pages


def _render_eval_report(
    report: EvalReport,
    *,
    width: int,
    settings: Settings,
) -> str:
    """Render the full retrieval eval report.

    Args:
        report: Evaluation report to render.
        width: Output width in columns.
        settings: Application settings with eval path and retrieval depths.

    Returns:
        Rendered plain-text eval report.
    """
    dataset_path = settings.eval.path
    limit = settings.retrieval.limit
    candidate_limit = settings.retrieval.candidate_limit
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, force_terminal=False, color_system=None)
    console.print(
        f"[bold]Retrieval Eval[/bold] — {len(report.rrf)} cases, "
        f"top {limit} from {candidate_limit} candidates"
    )
    console.print(
        f"[dim]Dataset: {escape(str(dataset_path))} · neighbors excluded · "
        f"candidate recall@{candidate_limit}: {report.candidate_recall:.1%}[/dim]"
    )
    console.print()

    summary_table = Table(title="Summary", box=box.ROUNDED)
    summary_table.add_column("Stage", style="bold")
    summary_table.add_column(f"nDCG@{limit}", justify="right", no_wrap=True)
    summary_table.add_column(f"Recall@{limit}", justify="right", no_wrap=True)
    summary_table.add_column(f"MRR@{limit}", justify="right", no_wrap=True)
    stages = (("Hybrid", report.rrf), ("Hybrid + Rerank", report.rerank))
    summaries = {label: summarize(label, stage_results) for label, stage_results in stages}
    for label, summary in summaries.items():
        summary_table.add_row(
            label,
            f"{summary.ndcg:.3f}",
            f"{summary.recall:.1%}",
            f"{summary.mrr:.3f}",
        )
    hybrid_summary = summaries["Hybrid"]
    rerank_summary = summaries["Hybrid + Rerank"]
    summary_table.add_row(
        "Delta (Rerank - Hybrid)",
        f"{rerank_summary.ndcg - hybrid_summary.ndcg:+.3f}",
        f"{(rerank_summary.recall - hybrid_summary.recall) * 100:+.1f} pp",
        f"{rerank_summary.mrr - hybrid_summary.mrr:+.3f}",
        style="bold",
    )
    console.print(summary_table)
    console.print()

    per_query_table = Table(title="Per Query", box=box.ROUNDED)
    per_query_table.add_column("#", justify="right", no_wrap=True)
    per_query_table.add_column("Case / Query", overflow="fold", min_width=26)
    per_query_table.add_column("Pages", justify="center", no_wrap=True)
    per_query_table.add_column("Hybrid", justify="center", no_wrap=True)
    per_query_table.add_column("Hybrid + Rerank", justify="center", no_wrap=True)
    per_query_table.add_column("Winner", justify="center", no_wrap=True)
    for index, result in enumerate(report.rrf, start=1):
        case_cell = f"[bold]{escape(result.case.id)}[/]\n[dim]{escape(result.case.query)}[/]"
        per_query_table.add_row(
            str(index),
            case_cell,
            _pages_cell(result),
            _eval_status(result),
            _eval_status(report.rerank[index - 1]),
            _winner(result.score, report.rerank[index - 1].score),
        )
    console.print(per_query_table)
    ndcg_delta = rerank_summary.ndcg - hybrid_summary.ndcg
    ci_low, ci_high = bootstrap_ndcg_delta_ci(
        report.rrf,
        report.rerank,
        resamples=settings.eval.bootstrap_resamples,
        seed=settings.eval.bootstrap_seed,
    )
    console.print()
    console.print(
        f"[dim]nDCG delta (Rerank - Hybrid): {ndcg_delta:+.3f} · 95% bootstrap CI "
        f"[{ci_low:+.3f}, {ci_high:+.3f}] "
        f"({settings.eval.bootstrap_resamples} resamples)[/dim]"
    )
    return buffer.getvalue()


@app.command()
def query(
    text: Annotated[str, typer.Argument(help="Query text.")],
    db: Annotated[Path | None, typer.Option(help="LanceDB directory.")] = None,
    limit: Annotated[int | None, typer.Option(help="Maximum number of results.")] = None,
    candidates: Annotated[
        int | None,
        typer.Option(help="Number of hybrid-search candidates to rerank."),
    ] = None,
    neighbor_hits: Annotated[
        int | None,
        typer.Option(help="Top-ranked hits to expand with adjacent chunks."),
    ] = None,
) -> None:
    """Search the local LanceDB store for matching chunks.

    Args:
        text: Query text.
        db: LanceDB directory.
        limit: Maximum number of results.
        candidates: Number of hybrid-search candidates to rerank.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
    """
    config = _settings(
        retrieval={
            "db_path": db,
            "limit": limit,
            "candidate_limit": candidates,
            "neighbor_hits": neighbor_hits,
        }
    )
    hits = RetrievalService(config.retrieval).query(text)
    if not hits:
        typer.echo("No results.")
        return
    typer.echo(_render_results(hits, _terminal_width()), nl=False)


@app.command("eval")
def eval_dataset(
    dataset: Annotated[Path | None, typer.Argument(help="YAML eval dataset.")] = None,
    db: Annotated[Path | None, typer.Option(help="LanceDB directory.")] = None,
    limit: Annotated[
        int | None,
        typer.Option(help="Number of ranked hits to evaluate."),
    ] = None,
    candidates: Annotated[
        int | None,
        typer.Option(help="Number of hybrid-search candidates."),
    ] = None,
) -> None:
    """Evaluate retrieval quality on a labeled query dataset.

    Args:
        dataset: YAML eval dataset.
        db: LanceDB directory.
        limit: Number of ranked hits to evaluate.
        candidates: Number of hybrid-search candidates.
    """
    try:
        config = _settings(
            retrieval={
                "db_path": db,
                "limit": limit,
                "candidate_limit": candidates,
            },
            eval={"path": dataset},
        )
        if not config.eval.path.exists():
            typer.echo(f"Error: eval dataset not found: {config.eval.path}", err=True)
            raise typer.Exit(code=1)
        cases = load_eval_cases(config.eval.path)
        report = run_eval(cases, config)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        _render_eval_report(
            report,
            width=_terminal_width(),
            settings=config,
        ),
        nl=False,
    )


@app.command()
def ask(
    text: Annotated[str, typer.Argument(help="Question about the clip.")],
    clip: Annotated[
        Path,
        typer.Option(help="Video clip to analyze with the question."),
    ],
    db: Annotated[Path | None, typer.Option(help="LanceDB directory.")] = None,
    limit: Annotated[int | None, typer.Option(help="Maximum number of reranked results.")] = None,
    candidates: Annotated[
        int | None,
        typer.Option(help="Number of hybrid-search candidates to rerank."),
    ] = None,
    neighbor_hits: Annotated[
        int | None,
        typer.Option(help="Top-ranked hits to expand with adjacent chunks."),
    ] = None,
    frames_dir: Annotated[
        Path | None,
        typer.Option(help="Directory to save extracted frames instead of using a temporary one."),
    ] = None,
) -> None:
    """Review a video clip and answer a question about it.

    Args:
        text: Question about the clip.
        db: LanceDB directory.
        limit: Maximum number of reranked results.
        candidates: Number of hybrid-search candidates to rerank.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
        clip: Video clip to analyze.
        frames_dir: Optional directory to keep extracted frames for inspection.
    """
    try:
        config = _settings(
            retrieval={
                "db_path": db,
                "limit": limit,
                "candidate_limit": candidates,
                "neighbor_hits": neighbor_hits,
            }
        )
        directory = tempfile.TemporaryDirectory() if frames_dir is None else nullcontext(frames_dir)
        with directory as frame_dir:
            frames = select_major_frames(clip, Path(frame_dir), config.video)
            verdict = ClipReviewService(config).review(text, frames)
        output = f"Verdict: {verdict.verdict}\nReason: {verdict.reason}"
    except NoRulebookResultsError as exc:
        typer.echo("No results.")
        raise typer.Exit(code=1) from exc
    except (VideoProcessingError, FileNotFoundError) as exc:
        typer.echo(f"Video error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except OpenAIError as exc:
        typer.echo(f"LLM error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        typer.echo(f"LLM error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(output)


def main() -> None:
    """Run the rule-proof CLI."""
    app()
