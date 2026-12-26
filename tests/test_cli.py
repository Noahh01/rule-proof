from pathlib import Path

import pytest
from typer.testing import CliRunner

from rule_proof.agents.models import ClipVerdict
from rule_proof.cli import _format_text, _render_eval_report, _render_results, app
from rule_proof.eval import CaseResult, CaseScore, EvalCase, EvalReport
from rule_proof.retrieval.query import SearchHit
from rule_proof.retrieval.service import NoRulebookResultsError
from rule_proof.services.video_processor import SelectedFrame, VideoProcessingError
from rule_proof.settings import EvalSettings, RetrievalSettings, Settings, VideoSettings


def _report_settings() -> Settings:
    return Settings(
        retrieval=RetrievalSettings(_env_file=None, limit=5, candidate_limit=20),
        eval=EvalSettings(_env_file=None, path=Path("evals/nfl_rulebook.yaml")),
    )


def test_format_text_joins_pdf_lines_and_keeps_paragraphs() -> None:
    result = _format_text("line one\nline two\n\nsecond para\n", width=40)

    assert result == "line one line two\n\nsecond para"


def test_format_text_wraps_long_lines() -> None:
    result = _format_text("word " * 20, width=20)

    assert all(len(line) <= 20 for line in result.splitlines())


def test_render_results_shows_table_and_chunk_details() -> None:
    hit = SearchHit(
        chunk_id=41,
        doc_id="doc",
        page_start=4,
        page_end=5,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        text="rule text",
        relevance_score=0.5,
    )

    output = _render_results([hit], width=100)

    assert "Context (1 chunks)" in output
    assert "Chunk ID" in output
    assert "Source" in output
    assert "Pages" in output
    assert "Relevance" in output
    assert "41" in output
    assert "doc.pdf" in output
    assert "4-5" in output
    assert "0.5000" in output
    assert "1. 41 (doc.pdf)" in output
    assert "rule text" in output


def test_render_results_marks_neighbor() -> None:
    hit = SearchHit(
        chunk_id=42,
        doc_id="doc",
        page_start=4,
        page_end=4,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        text="neighbor text",
        relevance_score=0.0,
        is_neighbor=True,
    )

    output = _render_results([hit], width=100)

    assert "neighbor" in output
    assert "1. 42 (doc.pdf) [neighbor]" in output


def _eval_hit(chunk_id: int, page: int) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id="doc",
        page_start=page,
        page_end=page,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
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
        [_eval_hit(41, 50)],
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
        [_eval_hit(42, 49), _eval_hit(43, 50)],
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
        settings=_report_settings(),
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
        settings=_report_settings(),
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

    def fake_extract(
        source: Path,
        output_dir: Path,
        settings: VideoSettings,
    ) -> list[SelectedFrame]:
        calls["extract"] = (source, output_dir)
        return [SelectedFrame(0, 0.0, frame)]

    class FakeClipReviewService:
        def __init__(self, settings: Settings) -> None:
            calls["settings"] = settings

        def review(self, question: str, frames: list[SelectedFrame]) -> ClipVerdict:
            calls["review"] = (question, frames)
            return ClipVerdict(
                verdict="No penalty",
                reason="No foul visible [doc.pdf p. 50].",
            )

    def fail_retrieval_service(*args: object, **kwargs: object) -> object:
        raise AssertionError("clip path should retrieve inside ClipReviewService")

    monkeypatch.setattr("rule_proof.cli.select_major_frames", fake_extract)
    monkeypatch.setattr("rule_proof.cli.ClipReviewService", FakeClipReviewService)
    monkeypatch.setattr("rule_proof.cli.RetrievalService", fail_retrieval_service)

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
    extract_call = calls["extract"]
    assert isinstance(extract_call, tuple)
    assert extract_call[0] == clip
    review_call = calls["review"]
    assert isinstance(review_call, tuple)
    assert review_call[0] == "Was there a foul?"
    assert isinstance(review_call[1], list)
    assert review_call[1][0].path == frame
    settings = calls["settings"]
    assert isinstance(settings, Settings)
    assert settings.retrieval.limit == 3
    assert settings.retrieval.candidate_limit == 10
    assert settings.retrieval.neighbor_hits == 1


def test_ask_with_clip_can_keep_frames_in_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    frames_dir = tmp_path / "frames"
    frame = frames_dir / "frame_000001.jpg"
    calls: dict[str, object] = {}

    def fake_select(
        source: Path,
        output_dir: Path,
        settings: VideoSettings,
    ) -> list[SelectedFrame]:
        calls["output_dir"] = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        frame.write_bytes(b"jpg")
        return [SelectedFrame(0, 0.0, frame)]

    class FakeClipReviewService:
        def __init__(self, settings: Settings) -> None:
            pass

        def review(self, question: str, frames: list[SelectedFrame]) -> ClipVerdict:
            return ClipVerdict(verdict="No penalty", reason="reason")

    monkeypatch.setattr("rule_proof.cli.select_major_frames", fake_select)
    monkeypatch.setattr("rule_proof.cli.ClipReviewService", FakeClipReviewService)

    result = CliRunner().invoke(
        app,
        ["ask", "What happened?", "--clip", str(clip), "--frames-dir", str(frames_dir)],
    )

    assert result.exit_code == 0
    assert calls["output_dir"] == frames_dir
    assert frame.exists()


def test_ask_with_clip_reports_no_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    monkeypatch.setattr(
        "rule_proof.cli.select_major_frames",
        lambda source, output_dir, settings: [SelectedFrame(0, 0.0, frame)],
    )

    class FailingClipReviewService:
        def __init__(self, settings: Settings) -> None:
            pass

        def review(self, question: str, frames: list[SelectedFrame]) -> ClipVerdict:
            raise NoRulebookResultsError("No rulebook results found")

    monkeypatch.setattr("rule_proof.cli.ClipReviewService", FailingClipReviewService)

    result = CliRunner().invoke(app, ["ask", "What happened?", "--clip", str(clip)])

    assert result.exit_code == 1
    assert "No results." in result.output


def test_ask_with_clip_reports_processing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"source")

    def fake_extract(
        source: Path,
        output_dir: Path,
        settings: VideoSettings,
    ) -> list[SelectedFrame]:
        raise VideoProcessingError("video failed")

    monkeypatch.setattr("rule_proof.cli.select_major_frames", fake_extract)

    result = CliRunner().invoke(app, ["ask", "What happened?", "--clip", str(clip)])

    assert result.exit_code == 1
    assert "Video error: video failed" in result.output
