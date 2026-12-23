from pathlib import Path

import pytest
from typer.testing import CliRunner

from rule_proof.agents.models import ClipVerdict
from rule_proof.cli import _format_text, _render_eval_report, _render_results, app
from rule_proof.eval import CaseResult, CaseScore, EvalCase, EvalReport
from rule_proof.retrieval.multi_query import NoRulebookResultsError
from rule_proof.retrieval.query import SearchHit
from rule_proof.services.video_processor import VideoProcessingError


def test_format_text_joins_pdf_lines_and_keeps_paragraphs() -> None:
    result = _format_text("line one\nline two\n\nsecond para\n", width=40)

    assert result == "line one line two\n\nsecond para"


def test_format_text_wraps_long_lines() -> None:
    result = _format_text("word " * 20, width=20)

    assert all(len(line) <= 20 for line in result.splitlines())


def test_render_results_shows_table_and_chunk_details() -> None:
    hit = SearchHit(
        chunk_id="chunk-1",
        doc_id="doc",
        chunk_index=0,
        page_start=4,
        page_end=5,
        source_file="doc.pdf",
        text="rule text",
        relevance_score=0.5,
    )

    output = _render_results([hit], width=100)

    assert "Context (1 chunks)" in output
    assert "Chunk ID" in output
    assert "Source" in output
    assert "Pages" in output
    assert "Relevance" in output
    assert "chunk-1" in output
    assert "doc.pdf" in output
    assert "4-5" in output
    assert "0.5000" in output
    assert "1. chunk-1" in output
    assert "rule text" in output


def test_render_results_marks_neighbor() -> None:
    hit = SearchHit(
        chunk_id="chunk-2",
        doc_id="doc",
        chunk_index=1,
        page_start=4,
        page_end=4,
        source_file="doc.pdf",
        text="neighbor text",
        relevance_score=0.0,
        is_neighbor=True,
    )

    output = _render_results([hit], width=100)

    assert "neighbor" in output
    assert "1. chunk-2 (doc.pdf) [neighbor]" in output


def _eval_hit(chunk_id: str, page: int) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id="doc",
        chunk_index=0,
        page_start=page,
        page_end=page,
        source_file="doc.pdf",
        text="rule text",
        relevance_score=0.5,
    )


def test_render_eval_report_shows_summary_and_winner() -> None:
    case = EvalCase(
        id="facemask",
        query="What is a facemask foul?",
        expected_pages=[50],
        related_pages=[49],
    )
    rrf = CaseResult(
        case,
        [_eval_hit("rrf-hit", 50)],
        CaseScore(
            ndcg=1.0,
            recall=1.0,
            mrr=1.0,
            first_relevant_rank=1,
            first_relevant_grade=2,
        ),
    )
    rerank = CaseResult(
        case,
        [_eval_hit("rerank-related", 49), _eval_hit("rerank-hit", 50)],
        CaseScore(
            ndcg=0.86,
            recall=1.0,
            mrr=1.0,
            first_relevant_rank=1,
            first_relevant_grade=1,
        ),
    )

    output = _render_eval_report(
        EvalReport(rrf=[rrf], rerank=[rerank], candidate_recall=1.0),
        width=120,
        dataset_path=Path("evals/nfl_rulebook.yaml"),
        limit=5,
        candidate_limit=20,
    )

    assert "Retrieval Eval" in output
    assert "top 5 from 20 candidates" in output
    assert "candidate recall@20: 100.0%" in output
    assert "nDCG@5" in output
    assert "Delta (Rerank - Hybrid)" in output
    assert "facemask" in output
    assert "related 49" in output
    assert "#1 p. 50" in output
    assert "#1 p. 49 rel" in output
    assert "95% bootstrap CI" in output
    assert "Hybrid + Rerank" in output
    assert "Hybrid" in output
    assert "RRF" not in output
    assert "RERANK" not in output
    assert "Tie" not in output


def test_render_eval_report_shows_no_hits_and_tie() -> None:
    case = EvalCase(id="obscure", query="What is an obscure rule?", expected_pages=[1])
    score = CaseScore(
        ndcg=0.0,
        recall=0.0,
        mrr=0.0,
        first_relevant_rank=None,
        first_relevant_grade=None,
    )

    output = _render_eval_report(
        EvalReport(
            rrf=[CaseResult(case, [], score)],
            rerank=[CaseResult(case, [], score)],
            candidate_recall=0.0,
        ),
        width=120,
        dataset_path=Path("evals/nfl_rulebook.yaml"),
        limit=5,
        candidate_limit=20,
    )

    assert "candidate recall@20: 0.0%" in output
    assert "miss (no hits)" in output
    assert "Hybrid + Rerank" in output
    assert "Tie" in output


def test_ask_with_clip_retrieves_context_and_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    calls: dict[str, object] = {}

    def fake_extract(source: Path, output_dir: Path, *, fps: float) -> list[Path]:
        calls["extract"] = (source, fps)
        return [frame]

    def fake_review(
        question: str,
        frames: list[Path],
        *,
        fps: float,
        db_path: Path,
        limit: int,
        candidate_limit: int,
        neighbor_hits: int,
    ) -> ClipVerdict:
        calls["review"] = (
            question,
            frames,
            fps,
            db_path,
            limit,
            candidate_limit,
            neighbor_hits,
        )
        return ClipVerdict(
            verdict="No penalty",
            reason="No foul visible [doc.pdf p. 50].",
        )

    def fail_query_chunks(*args: object, **kwargs: object) -> list[SearchHit]:
        raise AssertionError("clip path should retrieve inside review_clip")

    monkeypatch.setattr("rule_proof.cli.extract_frames", fake_extract)
    monkeypatch.setattr("rule_proof.cli.review_clip", fake_review)
    monkeypatch.setattr("rule_proof.cli.query_chunks", fail_query_chunks)

    result = CliRunner().invoke(
        app,
        [
            "ask",
            "Was there a foul?",
            "--clip",
            str(clip),
            "--limit",
            "3",
            "--candidates",
            "10",
            "--neighbor-hits",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert result.output.strip() == (
        "Verdict: No penalty\nReason: No foul visible [doc.pdf p. 50]."
    )
    assert calls["extract"] == (clip, 5.0)
    review_call = calls["review"]
    assert isinstance(review_call, tuple)
    assert review_call[0] == "Was there a foul?"
    assert review_call[1] == [frame]
    assert review_call[2] == 5.0
    assert review_call[4:7] == (3, 10, 1)


def test_ask_without_clip_uses_text_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits = [_eval_hit("chunk-1", 50)]
    monkeypatch.setattr("rule_proof.cli.query_chunks", lambda *args, **kwargs: hits)
    monkeypatch.setattr(
        "rule_proof.cli.answer_rulebook_question",
        lambda text, context: "text only",
    )

    def fail_extract(source: Path, output_dir: Path, *, fps: float) -> list[Path]:
        raise AssertionError("clip extraction should not run")

    monkeypatch.setattr("rule_proof.cli.extract_frames", fail_extract)

    result = CliRunner().invoke(app, ["ask", "What is a foul?"])

    assert result.exit_code == 0
    assert result.output.strip() == "text only"


def test_ask_with_clip_reports_no_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    monkeypatch.setattr(
        "rule_proof.cli.extract_frames",
        lambda source, output_dir, *, fps: [frame],
    )

    def fake_review(*args: object, **kwargs: object) -> ClipVerdict:
        raise NoRulebookResultsError("No rulebook results found")

    monkeypatch.setattr("rule_proof.cli.review_clip", fake_review)

    result = CliRunner().invoke(app, ["ask", "What happened?", "--clip", str(clip)])

    assert result.exit_code == 1
    assert "No results." in result.output


def test_ask_with_clip_reports_processing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")

    def fake_extract(source: Path, output_dir: Path, *, fps: float) -> list[Path]:
        raise VideoProcessingError("ffmpeg failed")

    monkeypatch.setattr("rule_proof.cli.extract_frames", fake_extract)

    result = CliRunner().invoke(app, ["ask", "What happened?", "--clip", str(clip)])

    assert result.exit_code == 1
    assert "Video error: ffmpeg failed" in result.output
