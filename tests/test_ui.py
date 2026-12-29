from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rule_proof.agents.models import (
    ClipEvidenceFrame,
    ClipReviewResult,
    ClipVerdict,
)
from rule_proof.settings import RetrievalSettings, Settings
from rule_proof.ui import components, runtime
from rule_proof.ui.presets import DEFAULT_QUESTION, PRESET_QUESTIONS

APP_PATH = Path(__file__).parents[1] / "src" / "rule_proof" / "ui" / "app.py"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        retrieval=RetrievalSettings(_env_file=None, db_path=tmp_path / "lancedb"),
    )


def test_verdict_styles_map_known_verdicts_to_colors() -> None:
    assert components.verdict_style("Penalty").slug == "penalty"
    assert components.verdict_style("No penalty").slug == "no-penalty"
    assert components.verdict_style("Insufficient evidence").slug == "insufficient"
    assert components.verdict_style("Something else").slug == "neutral"


def test_format_timestamp_uses_seconds() -> None:
    assert components.format_timestamp(1.256) == "1.26s"


def test_extract_citations_deduplicates_and_keeps_order() -> None:
    reason = (
        "First rule [rulebook.pdf p. 50]. Repeat [rulebook.pdf p. 50], "
        "then pages [rulebook.pdf pp. 42-43]."
    )

    assert components.extract_citations(reason) == (
        "rulebook.pdf p. 50",
        "rulebook.pdf pp. 42-43",
    )


def test_extract_citations_accepts_rulebook_title_without_pdf_suffix() -> None:
    reason = "Late hit [2026 NFL Rulebook p. 33] and [2026 NFL Rulebook pp. 33-35]."

    assert components.extract_citations(reason) == (
        "2026 NFL Rulebook p. 33",
        "2026 NFL Rulebook pp. 33-35",
    )
    assert '<span class="rp-citation">[2026 NFL Rulebook p. 33]</span>' in components.reason_html(
        reason
    )


def test_reason_html_escapes_text_and_marks_citations() -> None:
    rendered = components.reason_html(
        "<script>alert(1)</script> See [rules.pdf p. 7].\n\nSecond paragraph."
    )

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert '<span class="rp-citation">[rules.pdf p. 7]</span>' in rendered
    assert rendered.count("<p>") == 2


def test_citations_html_is_empty_without_citations() -> None:
    assert components.citations_html(()) == ""

    rendered = components.citations_html(("rules.pdf p. 7",))

    assert "Cited pages" in rendered
    assert "[rules.pdf p. 7]" in rendered


def test_verdict_html_uses_verdict_style_and_escapes_question() -> None:
    rendered = components.verdict_html("No penalty", "Was there a <foul>?")

    assert "rp-verdict--no-penalty" in rendered
    assert "No penalty" in rendered
    assert "&lt;foul&gt;" in rendered


def test_rule_panel_html_combines_reason_and_citations() -> None:
    rendered = components.rule_panel_html("Rule text [rules.pdf p. 7].")

    assert "rp-rule-panel" in rendered
    assert "rp-reason" in rendered
    assert "Cited pages" in rendered
    assert "[rules.pdf p. 7]" in rendered


def test_step_header_and_section_header_escape_text() -> None:
    step = components.step_header_html("01", "Choose a <clip>", "Upload it.")
    section = components.section_header_html("Evidence", "3 selected frames")

    assert "01" in step
    assert "Choose a &lt;clip&gt;" in step
    assert "Evidence" in section
    assert "3 selected frames" in section


def test_carousel_html_renders_timestamped_frames() -> None:
    frame = ClipEvidenceFrame(
        timestamp=0.5,
        data_url="data:image/jpeg;base64,abc",
    )

    rendered = components.carousel_html((frame,))

    assert "rp-carousel" in rendered
    assert "data:image/jpeg;base64,abc" in rendered
    assert "0.50s" in rendered
    assert 'alt="Selected clip frame at 0.50s"' in rendered
    assert 'id="rp-frame-0"' in rendered
    assert 'for="rp-frame-0"' in rendered
    assert 'id="rp-frame-close"' in rendered
    assert 'class="rp-lightbox"' in rendered
    assert "No evidence frames" in components.carousel_html(())


def test_brand_and_verdict_icons_are_img_data_uris() -> None:
    brand = components.brand_html(meta="Clip review", version="0.1.0")
    verdict = components.verdict_html("Penalty", "Was there a foul?")

    assert '<img src="data:image/svg+xml;base64,' in brand
    assert "<svg" not in brand
    assert '<span class="rp-version">v0.1.0</span>' in brand
    assert '<img src="data:image/svg+xml;base64,' in verdict
    assert "<svg" not in verdict


def test_loading_html_is_user_facing_and_hides_internal_names() -> None:
    rendered = components.loading_html()

    assert "Reviewing the clip" in rendered
    assert "Sampling frames" in rendered
    assert "Observing the clip" in rendered
    assert "Checking the rulebook" in rendered
    assert "Writing the verdict" in rendered
    assert "0s elapsed" in rendered
    assert "AgentOS" not in rendered
    assert "scrollIntoView" in rendered


def test_loading_html_shows_escaped_clip_and_question_context() -> None:
    rendered = components.loading_html(
        clip_name="my <clip>.mp4",
        question="Was there a <foul>?",
    )

    assert "my &lt;clip&gt;.mp4" in rendered
    assert "Was there a &lt;foul&gt;?" in rendered
    assert "<foul>" not in rendered


def test_error_html_escapes_message() -> None:
    rendered = components.error_html("<boom>", title="Video error")

    assert "Video error" in rendered
    assert "&lt;boom&gt;" in rendered


def test_video_mime_type_handles_supported_and_unknown_formats() -> None:
    assert runtime.video_mime_type(Path("clip.mp4")) == "video/mp4"
    assert runtime.video_mime_type(Path("clip.MOV")) == "video/quicktime"
    with pytest.raises(ValueError, match="Unsupported video format"):
        runtime.video_mime_type(Path("clip.avi"))


def test_format_file_size_picks_units() -> None:
    assert components.format_file_size(512) == "512 B"
    assert components.format_file_size(2048) == "2.0 KB"
    assert components.format_file_size(5 * 1024 * 1024) == "5.0 MB"


def test_clip_meta_html_escapes_name_and_shows_details() -> None:
    rendered = components.clip_meta_html("my <clip>.mp4", ".mp4", 5 * 1024 * 1024)

    assert "my &lt;clip&gt;.mp4" in rendered
    assert "MP4" in rendered
    assert "5.0 MB" in rendered


def test_report_html_includes_verdict_reason_citations_and_frames() -> None:
    frames = (
        ClipEvidenceFrame(timestamp=0.0, data_url="data:image/jpeg;base64,aaa"),
        ClipEvidenceFrame(timestamp=1.25, data_url="data:image/jpeg;base64,bbb"),
    )
    report = components.report_html(
        question="Was there a foul?",
        verdict="Penalty",
        reason="Contact to the head [rules.pdf p. 12].",
        clip_name="clip1.mp4",
        frames=frames,
        version="0.1.0",
    )

    assert report.startswith("<!doctype html>")
    assert "rule-proof NFL review — clip1.mp4" in report
    assert "Was there a foul?" in report
    assert "Penalty" in report
    assert "Reasoning" in report
    assert "Contact to the head" in report
    assert "rules.pdf p. 12" in report
    assert '<span class="rp-citation">[rules.pdf p. 12]</span>' in report
    assert "color: #f2e3b7" in report
    assert "Evidence" in report
    assert "data:image/jpeg;base64,aaa" in report
    assert "data:image/jpeg;base64,bbb" in report
    assert "0.00s" in report
    assert "1.25s" in report
    assert "Generated with rule-proof v0.1.0" in report
    assert "@media print" in report


def test_save_uploaded_clip_sanitizes_name_and_writes_bytes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    path = runtime.save_uploaded_clip(
        "../../My Clip (1).mp4",
        b"clip-bytes",
        settings.retrieval,
        "review-1",
    )

    assert path == tmp_path / "uploads" / "review-1" / "My_Clip_1.mp4"
    assert path.read_bytes() == b"clip-bytes"


def test_save_uploaded_clip_rejects_bad_input(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(ValueError, match="Unsupported video format"):
        runtime.save_uploaded_clip("clip.avi", b"clip", settings.retrieval, "review-1")
    with pytest.raises(ValueError, match="empty"):
        runtime.save_uploaded_clip("clip.mp4", b"", settings.retrieval, "review-1")


def test_run_review_returns_backend_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    frames = [ClipEvidenceFrame(timestamp=1.25, data_url="data:image/jpeg;base64,abc")]
    result = ClipReviewResult(
        verdict=ClipVerdict(
            verdict="Penalty",
            reason="Forcible contact [rules.pdf p. 12].",
        ),
        frames=frames,
    )
    calls: list[tuple[str, Path, object, float, float | None]] = []

    def fake_request(
        question: str,
        source: Path,
        agentos: object,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
    ) -> ClipReviewResult:
        assert agentos == settings.agentos
        calls.append((question, source, agentos, start_seconds, end_seconds))
        return result

    monkeypatch.setattr(runtime, "request_review", fake_request)

    outcome = runtime.run_review(
        "Was there a foul?",
        clip_path,
        agentos=settings.agentos,
        start_seconds=1.5,
        end_seconds=9.0,
    )

    assert calls == [("Was there a foul?", clip_path, settings.agentos, 1.5, 9.0)]
    assert outcome.verdict == result.verdict
    assert outcome.question == "Was there a foul?"
    assert outcome.clip_path == clip_path
    assert outcome.frames == tuple(frames)
    assert outcome.start_seconds == 1.5
    assert outcome.end_seconds == 9.0


def test_app_enforces_max_action_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["current_clip"] = clip
    at.run()

    assert not at.exception
    assert len(at.slider) == 1
    assert at.slider[0].value == (0.0, 15.0)
    review_button = next(button for button in at.button if button.label == "Review clip")
    assert not review_button.disabled

    at.slider[0].set_value((5.0, 25.0)).run()

    review_button = next(button for button in at.button if button.label == "Review clip")
    assert review_button.disabled
    assert any("Action window too long" in html.value for html in at.html)

    at.slider[0].set_value((15.0, 15.0)).run()

    review_button = next(button for button in at.button if button.label == "Review clip")
    assert not review_button.disabled


def test_app_renders_landing_state_with_review_disabled_until_ready() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    assert at.pills[0].value == DEFAULT_QUESTION
    assert at.pills[0].label == "Preset questions"
    assert len(at.text_area) == 0
    assert not at.file_uploader[0].accept_multiple_files
    assert at.button[0].label == "Review clip"
    assert at.button[0].disabled

    at.run()
    assert not at.exception
    assert at.button[0].disabled


def test_pending_review_shows_only_loader(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["current_clip"] = clip
    at.session_state["pending_review"] = runtime.PendingReview(
        question=DEFAULT_QUESTION,
        clip_path=clip,
    )
    at.session_state["review_running"] = True
    at.run()

    assert not at.exception
    assert len(at.button) == 0
    assert len(at.pills) == 0
    assert len(at.file_uploader) == 0


def test_results_new_report_resets_review_state(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    outcome = runtime.ReviewOutcome(
        verdict=ClipVerdict(verdict="Penalty", reason="Contact [rules.pdf p. 12]."),
        question="Was it a catch?",
        clip_path=clip,
        frames=(ClipEvidenceFrame(timestamp=0.5, data_url="data:image/jpeg;base64,abc"),),
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["review_result"] = outcome
    at.session_state["current_clip"] = clip
    at.run()

    assert [button.label for button in at.button] == ["New report"]

    at.button[0].click().run()
    assert "current_clip" not in at.session_state
    assert at.pills[0].value == DEFAULT_QUESTION
    assert [button.label for button in at.button] == ["Review clip"]


def test_app_switches_to_rule_expert_chat_and_new_chat_clears_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, object]] = []

    def fake_request(question: str, session_id: str, agentos: object) -> str:
        calls.append((question, session_id, agentos))
        return "A catch requires control [2026 NFL Rulebook p. 31]."

    monkeypatch.setattr(runtime, "request_rule_expert", fake_request)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    at.segmented_control[0].set_value("Rule expert").run()

    assert not at.exception
    assert any("Ask the rulebook" in html.value for html in at.html)
    assert len(at.chat_input) == 1
    assert any(button.label == "New chat" for button in at.button)

    session_id = at.session_state["rule_expert_session"]
    at.chat_input[0].set_value("What makes a catch complete?").run()

    assert not at.exception
    assert calls[0][0] == "What makes a catch complete?"
    assert calls[0][1] == session_id
    assert len(at.session_state["rule_expert_messages"]) == 2
    assert any("A catch requires control" in html.value for html in at.html)

    new_chat = next(button for button in at.button if button.label == "New chat")
    new_chat.click().run()

    assert not at.exception
    assert at.session_state["rule_expert_messages"] == []
    assert at.session_state["rule_expert_session"] != session_id


def test_preset_pills_cover_common_questions_without_free_text() -> None:
    assert "Is this a touchdown?" in PRESET_QUESTIONS

    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    at.pills[0].set_value("Was it a hip-drop tackle?").run()
    assert at.pills[0].value == "Was it a hip-drop tackle?"
    assert len(at.text_area) == 0
    assert not at.exception
