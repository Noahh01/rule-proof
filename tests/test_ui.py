import time
from concurrent.futures import Future
from pathlib import Path
from typing import get_args

import pytest
from streamlit.testing.v1 import AppTest

from rule_proof.agents.models import (
    ClipEvidenceFrame,
    ClipReviewResult,
    ClipVerdict,
    VerdictLabel,
)
from rule_proof.citations import extract_citations
from rule_proof.settings import RetrievalSettings, Settings
from rule_proof.ui import components, formatting, report, runtime, theme
from rule_proof.ui.presets import (
    DEFAULT_QUESTION,
    PENALTY_VISIBLE_COUNT,
    PRESET_QUESTION_GROUPS,
    PRESET_QUESTIONS,
    RULE_EXPERT_SUGGESTIONS,
)

APP_PATH = Path(__file__).parents[1] / "src" / "rule_proof" / "ui" / "app.py"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        retrieval=RetrievalSettings(_env_file=None, db_path=tmp_path / "lancedb"),
    )


def _button(at: AppTest, label: str) -> object:
    return next(button for button in at.button if button.label == label)


def _html_text(at: AppTest) -> str:
    return "\n".join(html.value for html in at.html)


def _wait_until(at: AppTest, predicate: object, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():  # type: ignore[operator]
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for app state")
        at.run()
        time.sleep(0.01)


def _open_clip_mode(at: AppTest) -> None:
    _button(at, "Evaluate a clip").click().run()


def _goto_question_step(at: AppTest, clip: Path) -> None:
    at.run()
    _open_clip_mode(at)
    at.session_state["current_clip"] = clip
    at.run()
    _button(at, "Continue").click().run()
    assert at.session_state["wizard_step"] == 2


def _outcome(
    question: str,
    clip_path: Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> runtime.ReviewOutcome:
    return runtime.ReviewOutcome(
        verdict=ClipVerdict(
            verdict="Catch",
            reason="Control and a football move [2026 NFL Rulebook p. 31].",
        ),
        question=question,
        clip_path=clip_path,
        frames=(ClipEvidenceFrame(timestamp=1.25, data_url="data:image/jpeg;base64,abc"),),
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )


def test_verdict_styles_cover_every_verdict_family() -> None:
    labels = get_args(VerdictLabel)
    assert set(labels) <= set(theme.VERDICT_STYLES)
    slugs = [theme.verdict_style(label).slug for label in labels]
    assert len(set(slugs)) == len(labels)
    assert "neutral" not in slugs
    for label in labels:
        style = theme.verdict_style(label)
        assert style.color != "#6E6A60"
        assert style.icon
    assert theme.verdict_style("Something else").slug == "neutral"


def test_window_label_formats_selected_range_and_duration() -> None:
    assert formatting.window_label(0.0, 12.5, 30.0) == "0.0s – 12.5s · 12.5s of 30s"
    rendered = components.window_summary_html(2.0, 9.0, 15.0)
    assert "2.0s – 9.0s · 7.0s of 15s" in rendered


def test_format_timestamp_uses_seconds() -> None:
    assert formatting.format_timestamp(1.256) == "1.26s"


def test_extract_citations_deduplicates_and_keeps_order() -> None:
    reason = (
        "First rule [rulebook.pdf p. 50]. Repeat [rulebook.pdf p. 50], "
        "then pages [rulebook.pdf pp. 42-43]."
    )

    assert extract_citations(reason) == (
        "rulebook.pdf p. 50",
        "rulebook.pdf pp. 42-43",
    )


def test_extract_citations_accepts_rulebook_title_without_pdf_suffix() -> None:
    reason = "Late hit [2026 NFL Rulebook p. 33] and [2026 NFL Rulebook pp. 33-35]."

    assert extract_citations(reason) == (
        "2026 NFL Rulebook p. 33",
        "2026 NFL Rulebook pp. 33-35",
    )
    assert '<span class="rp-citation">[2026 NFL Rulebook p. 33]</span>' in report.reason_html(
        reason
    )


def test_reason_html_escapes_text_and_marks_citations() -> None:
    rendered = report.reason_html(
        "<script>alert(1)</script> See [rules.pdf p. 7].\n\nSecond paragraph."
    )

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert '<span class="rp-citation">[rules.pdf p. 7]</span>' in rendered
    assert rendered.count("<p>") == 2


def test_citations_html_is_empty_without_citations() -> None:
    assert report.citations_html(()) == ""

    rendered = report.citations_html(("rules.pdf p. 7",))

    assert "Cited pages" in rendered
    assert "[rules.pdf p. 7]" in rendered
    assert "Sources" in report.citations_html(("rules.pdf p. 7",), label="Sources")


def test_verdict_html_uses_verdict_style_and_escapes_context() -> None:
    rendered = report.verdict_html(
        "No penalty",
        "Was there a <foul>?",
        clip_name="clip<1>.mp4",
        window="0.0s – 5.0s · 5.0s of 10s",
    )

    assert "rp-verdict--no-penalty" in rendered
    assert "No penalty" in rendered
    assert "&lt;foul&gt;" in rendered
    assert "clip&lt;1&gt;.mp4" in rendered
    assert "0.0s – 5.0s" in rendered


def test_rule_panel_html_combines_reason_and_citations() -> None:
    rendered = report.rule_panel_html("Rule text [rules.pdf p. 7].")

    assert "rp-rule-panel" in rendered
    assert "rp-reason" in rendered
    assert "Cited pages" in rendered
    assert "[rules.pdf p. 7]" in rendered


def test_step_header_and_section_header_escape_text() -> None:
    step = components.step_header_html("Choose a <clip>", "Upload it.")
    section = components.section_header_html("Evidence", "3 selected frames")

    assert "Choose a &lt;clip&gt;" in step
    assert "Upload it." in step
    assert "Evidence" in section
    assert "3 selected frames" in section


def test_stepper_marks_active_and_complete_steps() -> None:
    active = components.stepper_html(2)
    assert 'aria-current="step"' in active
    assert "rp-stepper__item--active" in active
    assert "rp-stepper__item--done" in active
    assert "Clip" in active and "Question" in active and "Review" in active

    complete = components.stepper_html(3, complete=True)
    assert 'aria-current="step"' not in complete
    assert complete.count("rp-stepper__item--done") == 3


def test_landing_and_mode_card_components() -> None:
    intro = components.landing_intro_html()
    assert "Check the call against the" in intro
    assert "rp-mark" in intro
    assert "rulebook" in intro
    assert "Evaluate your clips" in intro
    assert "chat with the rule expert agent" in intro

    facts = components.landing_facts_html()
    assert "Local retrieval" in facts
    assert "Up to 15 seconds" in facts

    clip = components.mode_card_html(
        kind="clip",
        title="Evaluate your clips",
        description="Upload a play.",
        tags=("Penalties", "Catches"),
    )
    expert = components.mode_card_html(
        kind="rule_expert",
        title="Chat with the rule expert",
        description="Ask a question.",
        tags=("Definitions",),
    )

    assert "Evaluate your clips" in clip
    assert "rp-mode-card--primary" in clip
    assert "Penalties" in clip
    assert "Example review" in clip
    assert "Was it a catch?" in clip
    assert "Chat with the rule expert" in expert
    assert "rp-mode-card--secondary" in expert
    assert "Definitions" in expert
    assert "Example chat" in expert
    assert "What makes a catch complete?" in expert
    assert '<img src="data:image/svg+xml;base64,' in clip
    assert "<svg" not in clip


def test_chat_scroll_html_targets_transcript_with_token() -> None:
    script = components.chat_scroll_html("2-1-0")

    assert "chat-scroll:2-1-0" in script
    assert ".st-key-chat-transcript" in script
    assert "el.scrollHeight" in script
    assert "MutationObserver" in script
    assert "prefers-reduced-motion" in script


def test_chat_role_label_shows_timestamp() -> None:
    rendered = components.chat_role_label_html("assistant", "6:49 PM")

    assert "Rule Expert" in rendered
    assert "rp-chat-role__time" in rendered
    assert "6:49 PM" in rendered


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
    brand = report.brand_html(meta="Clip review")
    verdict = report.verdict_html("Penalty", "Was there a foul?")

    assert '<img src="data:image/svg+xml;base64,' in brand
    assert "<svg" not in brand
    assert "rp-version" not in brand
    assert "2026" not in brand
    assert '<img src="data:image/svg+xml;base64,' in verdict
    assert "<svg" not in verdict


def test_loading_html_is_user_facing_and_shows_stages_without_fake_bar() -> None:
    rendered = components.loading_html()

    assert "Reviewing the clip" in rendered
    assert "Sampling frames" in rendered
    assert "Observing clip" in rendered
    assert "Retrieving rules" in rendered
    assert "Deciding verdict" in rendered
    assert "0s elapsed" in rendered
    assert "rp-loading__bar" not in rendered
    assert "AgentOS" not in rendered
    assert "scrollIntoView" in rendered


def test_loading_html_shows_escaped_clip_question_and_window_context() -> None:
    rendered = components.loading_html(
        clip_name="my <clip>.mp4",
        question="Was there a <foul>?",
        window="0.0s – 12.5s · 12.5s of 30s",
    )

    assert "my &lt;clip&gt;.mp4" in rendered
    assert "Was there a &lt;foul&gt;?" in rendered
    assert "0.0s – 12.5s" in rendered
    assert "<foul>" not in rendered


def test_chat_components_render_roles_markdown_citations_and_status() -> None:
    empty = components.chat_empty_html()
    assert "Ask the rulebook" in empty
    assert "You" in components.chat_role_label_html("user")
    assert "Rule Expert" in components.chat_role_label_html("assistant")

    user = components.user_message_html("<script>hi</script>\nnext")
    assert "<script>" not in user
    assert "&lt;script&gt;hi&lt;/script&gt;<br>next" in user

    answer = components.answer_markdown(
        "<b>deep</b> [rules.pdf p. 7] and [2026 NFL Rulebook pp. 8-9]."
    )
    assert "&lt;b&gt;deep&lt;/b&gt;" in answer
    assert '<span class="rp-citation">[rules.pdf p. 7]</span>' in answer
    assert '<span class="rp-citation">[2026 NFL Rulebook pp. 8-9]</span>' in answer

    sources = components.chat_sources_html("Control [rules.pdf p. 7].")
    assert "Sources" in sources
    assert "[rules.pdf p. 7]" in sources
    assert components.chat_sources_html("No citation.") == ""
    assert "Searching the rulebook…" in components.chat_status_html()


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
    assert formatting.format_file_size(512) == "512 B"
    assert formatting.format_file_size(2048) == "2.0 KB"
    assert formatting.format_file_size(5 * 1024 * 1024) == "5.0 MB"


def test_clip_meta_html_escapes_name_and_shows_details() -> None:
    rendered = components.clip_meta_html("my <clip>.mp4", ".mp4", 5 * 1024 * 1024)

    assert "my &lt;clip&gt;.mp4" in rendered
    assert "MP4" in rendered
    assert "5.0 MB" in rendered


def test_report_html_uses_light_editorial_theme_and_includes_content() -> None:
    frames = (
        ClipEvidenceFrame(timestamp=0.0, data_url="data:image/jpeg;base64,aaa"),
        ClipEvidenceFrame(timestamp=1.25, data_url="data:image/jpeg;base64,bbb"),
    )
    html_report = report.report_html(
        question="Was there a foul?",
        verdict="Penalty",
        reason="Contact to the head [rules.pdf p. 12].",
        clip_name="clip1.mp4",
        frames=frames,
        version="1.0.0",
    )

    assert html_report.startswith("<!doctype html>")
    assert "rule-proof NFL review: clip1.mp4" in html_report
    assert "--canvas: #F7F5EF" in html_report
    assert "--ink: #161616" in html_report
    assert "gradient" not in html_report
    assert "Was there a foul?" in html_report
    assert "Penalty" in html_report
    assert "Reasoning" in html_report
    assert "Contact to the head" in html_report
    assert "rules.pdf p. 12" in html_report
    assert '<span class="rp-citation">[rules.pdf p. 12]</span>' in html_report
    assert "rp-verdict--penalty" in html_report
    assert "rp-verdict--no-penalty" in html_report
    assert "Evidence" in html_report
    assert "data:image/jpeg;base64,aaa" in html_report
    assert "data:image/jpeg;base64,bbb" in html_report
    assert "0.00s" in html_report
    assert "1.25s" in html_report
    assert "Generated with rule-proof v1.0.0" in html_report
    assert "@media print" in html_report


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


def test_landing_renders_brand_cards_and_no_mode_controls() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    labels = [button.label for button in at.button]
    assert "rule-proof" in labels
    assert "Evaluate a clip" in labels
    assert "Ask the rulebook" in labels
    assert "Back to modes" not in labels
    html = _html_text(at)
    assert "Check the call against the" in html
    assert "rp-mode-card" in html
    assert "Example review" in html
    assert "Example chat" in html
    assert "Penalties" in html
    assert "Definitions" in html
    assert "Local retrieval" in html
    assert "v1.0.0" in html
    assert "Source on GitHub" in html
    assert "Not affiliated with the NFL" in html
    assert len(at.pills) == 0
    assert len(at.chat_input) == 0
    assert len(at.file_uploader) == 0


def test_clip_mode_starts_with_stepper_and_disabled_continue() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _open_clip_mode(at.run())

    assert not at.exception
    assert at.session_state["view"] == "clip"
    assert at.session_state["wizard_step"] == 1
    labels = [button.label for button in at.button]
    assert "Back to modes" in labels
    assert "Continue" in labels
    assert _button(at, "Continue").disabled
    assert len(at.file_uploader) == 1
    html = _html_text(at)
    assert "rp-stepper" in html
    assert 'aria-current="step"' in html


def test_app_enforces_max_action_window_and_preview_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _open_clip_mode(at.run())
    at.session_state["current_clip"] = clip
    at.run()

    assert not at.exception
    assert len(at.slider) == 1
    assert at.slider[0].value == (0.0, 15.0)
    assert at.slider[0].proto.max == 30
    assert "0.0s – 15.0s · 15.0s of 30s" in _html_text(at)
    assert not _button(at, "Continue").disabled

    at.slider[0].set_value((10.0, 25.0)).run()

    assert "10.0s – 25.0s · 15.0s of 30s" in _html_text(at)
    assert not _button(at, "Continue").disabled

    at.slider[0].set_value((5.0, 25.0)).run()

    assert at.slider[0].value == (10.0, 25.0)
    assert "10.0s – 25.0s · 15.0s of 30s" in _html_text(at)

    at.slider[0].set_value((12.0, 25.0)).run()

    assert at.slider[0].value == (12.0, 25.0)
    assert "12.0s – 25.0s · 13.0s of 30s" in _html_text(at)

    at.slider[0].set_value((12.0, 14.0)).run()

    assert at.slider[0].value == (12.0, 17.0)
    assert "12.0s – 17.0s · 5.0s of 30s" in _html_text(at)

    _button(at, "First 15s").click().run()
    assert at.slider[0].value == (0.0, 15.0)


def test_short_clip_skips_crop_controls_and_reviews_whole_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 9.4)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _open_clip_mode(at.run())
    at.session_state["current_clip"] = clip
    at.run()

    assert not at.exception
    assert len(at.slider) == 0
    labels = [button.label for button in at.button]
    assert "First 15s" not in labels
    assert "Reset" not in labels
    assert "Replace clip" not in labels
    html = _html_text(at)
    assert "0.0s – 9.4s · 9.4s of 9.4s" in html
    assert any("whole clip is reviewed" in caption.value for caption in at.caption)

    _button(at, "Continue").click().run()

    assert at.session_state["wizard_step"] == 2
    window = at.session_state["wizard_window"]
    assert window[0] == 0.0
    assert window[1] == pytest.approx(9.4)


def test_uploaded_clip_saves_on_continue_and_keeps_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = tmp_path / "clip.mp4"
    monkeypatch.setattr(runtime, "probe_uploaded_duration", lambda data, suffix: 20.0)

    def fake_save(name: str, data: bytes, retrieval: object, review_id: str) -> Path:
        assert name == "clip.mp4"
        assert retrieval is not None
        assert review_id
        saved.write_bytes(data)
        return saved

    monkeypatch.setattr(runtime, "save_uploaded_clip", fake_save)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _open_clip_mode(at.run())
    at.file_uploader[0].upload("clip.mp4", b"video").run()

    assert not at.exception
    html = _html_text(at)
    assert "clip.mp4" in html
    assert "MP4" in html
    assert "5 B" in html
    assert "0.0s – 15.0s · 15.0s of 20s" in html
    assert not _button(at, "Continue").disabled

    _button(at, "Continue").click().run()

    assert at.session_state["current_clip"] == saved
    assert at.session_state["wizard_step"] == 2
    assert at.session_state["wizard_window"] == (0.0, 15.0)
    assert saved.read_bytes() == b"video"
    assert "clip.mp4" in _html_text(at)


def test_wizard_question_presets_custom_text_summary_and_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _goto_question_step(at, clip)

    assert not at.exception
    assert [pill.label for pill in at.pills] == list(PRESET_QUESTION_GROUPS)
    assert at.pills[0].value == DEFAULT_QUESTION
    html = _html_text(at)
    assert "clip.mp4" in html
    assert "0.0s – 15.0s · 15.0s of 30s" in html
    assert DEFAULT_QUESTION in html

    assert len(at.text_input) == 0
    scoring = next(pill for pill in at.pills if pill.label == "Scoring")
    scoring.set_value("Is this a touchdown?").run()
    assert at.session_state["review_question"] == "Is this a touchdown?"
    assert next(pill for pill in at.pills if pill.label == "Penalty").value is None
    assert "Is this a touchdown?" in _html_text(at)

    catch = next(pill for pill in at.pills if pill.label == "Catch")
    catch.set_value("Was it an incomplete pass?").run()
    assert at.session_state["review_question"] == "Was it an incomplete pass?"
    assert "Was it an incomplete pass?" in _html_text(at)

    hidden_count = len(PRESET_QUESTION_GROUPS["Penalty"]) - PENALTY_VISIBLE_COUNT
    more_button = next(button for button in at.button if button.label == f"+ {hidden_count} more")
    more_button.click().run()
    assert not any(button.label == f"+ {hidden_count} more" for button in at.button)
    penalty_pills = [pill for pill in at.pills if pill.label == "Penalty"]
    extra_penalty = penalty_pills[-1]
    extra_penalty.set_value("Was it taunting?").run()
    assert at.session_state["review_question"] == "Was it taunting?"
    assert "Was it taunting?" in _html_text(at)

    _button(at, "Back").click().run()
    assert at.session_state["wizard_step"] == 1
    assert not _button(at, "Continue").disabled


def test_review_success_shows_result_and_actions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)
    calls: list[tuple[str, float, float | None]] = []

    def fake_run_review(
        question: str,
        clip_path: Path,
        *,
        agentos: object,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
    ) -> runtime.ReviewOutcome:
        assert agentos is not None
        calls.append((question, start_seconds, end_seconds))
        return _outcome(
            question,
            clip_path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )

    monkeypatch.setattr(runtime, "run_review", fake_run_review)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _goto_question_step(at, clip)
    next(pill for pill in at.pills if pill.label == "Catch").set_value("Was it a catch?").run()
    _button(at, "Review clip").click().run()
    _wait_until(at, lambda: at.session_state["wizard_step"] == 4)

    assert not at.exception
    assert at.session_state["wizard_step"] == 4
    assert calls == [("Was it a catch?", 0.0, 15.0)]
    labels = [button.label for button in at.button]
    assert "Edit question" in labels
    assert "New review" in labels
    assert len(at.get("download_button")) == 1
    html = _html_text(at)
    assert "rp-verdict--catch" in html
    assert "Catch" in html
    assert "Was it a catch?" in html
    assert "clip.mp4 · 0.0s – 15.0s · 15.0s of 30s" in html
    assert '<span class="rp-citation">[2026 NFL Rulebook p. 31]</span>' in html
    assert "Cited pages" in html
    assert "1.25s" in html

    _button(at, "Edit question").click().run()

    assert not at.exception
    assert at.session_state["wizard_step"] == 2
    assert "review_result" not in at.session_state
    assert at.session_state["current_clip"] == clip
    assert at.session_state["wizard_window"] == (0.0, 15.0)
    assert next(pill for pill in at.pills if pill.label == "Catch").value == "Was it a catch?"
    assert "Was it a catch?" in _html_text(at)
    assert not _button(at, "Review clip").disabled

    _button(at, "Review clip").click().run()
    _wait_until(at, lambda: at.session_state["wizard_step"] == 4)
    _button(at, "New review").click().run()

    assert at.session_state["wizard_step"] == 1
    assert "current_clip" not in at.session_state
    assert "review_result" not in at.session_state
    assert at.session_state["review_question"] == DEFAULT_QUESTION
    assert _button(at, "Continue").disabled


def test_review_error_returns_to_question_step_with_inputs_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)

    def failing_review(*args: object, **kwargs: object) -> runtime.ReviewOutcome:
        raise runtime.AgentOSError("Could not reach AgentOS")

    monkeypatch.setattr(runtime, "run_review", failing_review)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _goto_question_step(at, clip)
    next(pill for pill in at.pills if pill.label == "Catch").set_value("Was it a catch?").run()
    _button(at, "Review clip").click().run()
    _wait_until(
        at,
        lambda: at.session_state["wizard_step"] == 2 and "pending_review" not in at.session_state,
    )

    assert not at.exception
    assert at.session_state["wizard_step"] == 2
    assert "pending_review" not in at.session_state
    assert next(pill for pill in at.pills if pill.label == "Catch").value == "Was it a catch?"
    assert at.session_state["current_clip"] == clip
    assert at.session_state["wizard_window"] == (0.0, 15.0)
    html = _html_text(at)
    assert "Review service offline" in html
    assert "rp-callout--error" in html
    assert "Was it a catch?" in html
    assert not _button(at, "Review clip").disabled


def test_pending_review_shows_status_without_form_controls(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.session_state["view"] = "clip"
    at.session_state["wizard_step"] = 3
    at.session_state["current_clip"] = clip
    at.session_state["wizard_window"] = (0.0, 10.0)
    at.session_state["wizard_duration"] = 30.0
    at.session_state["pending_review"] = runtime.PendingReview(
        question=DEFAULT_QUESTION,
        clip_path=clip,
        start_seconds=0.0,
        end_seconds=10.0,
    )
    at.session_state["review_job"] = Future()
    at.run()

    assert not at.exception
    assert len(at.pills) == 0
    assert len(at.file_uploader) == 0
    assert len(at.chat_input) == 0
    labels = [button.label for button in at.button]
    assert "Continue" not in labels
    assert "Review clip" not in labels
    html = _html_text(at)
    assert "Reviewing the clip" in html
    assert "Sampling frames" in html
    assert "Observing clip" in html
    assert "Retrieving rules" in html
    assert "Deciding verdict" in html
    assert "0s elapsed" in html
    assert "rp-stage" in html
    assert "--stage-index" in html
    assert "rp-loading__progress" not in html


def test_landing_resets_clip_and_preserves_rule_expert_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    monkeypatch.setattr(runtime, "probe_clip_duration", lambda path: 30.0)
    monkeypatch.setattr(
        runtime,
        "request_rule_expert",
        lambda question, session_id, agentos: "Control [rules.pdf p. 7].",
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    _goto_question_step(at, clip)
    next(pill for pill in at.pills if pill.label == "Scoring").set_value(
        "Is this a touchdown?"
    ).run()
    _button(at, "Back to modes").click().run()

    assert at.session_state["view"] == "landing"
    _open_clip_mode(at)
    assert at.session_state["wizard_step"] == 1
    assert "current_clip" not in at.session_state
    assert at.session_state["review_question"] == DEFAULT_QUESTION

    _button(at, "Back to modes").click().run()
    _button(at, "Ask the rulebook").click().run()
    at.chat_input[0].set_value("What makes a catch complete?").run()
    _wait_until(at, lambda: len(at.session_state["rule_expert_messages"]) == 2)
    _button(at, "Back to modes").click().run()
    _button(at, "Ask the rulebook").click().run()

    assert at.session_state["view"] == "rule_expert"
    assert len(at.session_state["rule_expert_messages"]) == 2
    assert not at.exception


def test_rule_expert_chat_flow_markdown_sources_and_new_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, object]] = []

    def fake_request(question: str, session_id: str, agentos: object) -> str:
        calls.append((question, session_id, agentos))
        return "A catch requires control [2026 NFL Rulebook p. 31]."

    monkeypatch.setattr(runtime, "request_rule_expert", fake_request)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    _button(at, "Ask the rulebook").click().run()

    assert not at.exception
    assert at.session_state["view"] == "rule_expert"
    labels = [button.label for button in at.button]
    assert "New chat" in labels
    for suggestion in RULE_EXPERT_SUGGESTIONS:
        assert suggestion in labels
    html = _html_text(at)
    assert "Ask the rulebook" in html
    assert len(at.chat_input) == 1
    assert at.chat_input[0].placeholder == "Ask about an NFL rule…"

    session_id = at.session_state["rule_expert_session"]
    at.chat_input[0].set_value("What makes a catch complete?").run()
    _wait_until(at, lambda: len(at.session_state["rule_expert_messages"]) == 2)

    assert not at.exception
    assert calls[0][0] == "What makes a catch complete?"
    assert calls[0][1] == session_id
    messages = at.session_state["rule_expert_messages"]
    assert len(messages) == 2
    markdown = "\n".join(item.value for item in at.markdown)
    assert '<span class="rp-citation">[2026 NFL Rulebook p. 31]</span>' in markdown
    html = _html_text(at)
    assert "A catch requires control" in markdown
    assert "Sources" in html
    assert "[2026 NFL Rulebook p. 31]" in html
    assert "rp-chat-role--user" in html
    assert "rp-chat-role--assistant" in html

    _button(at, "New chat").click().run()

    assert not at.exception
    assert at.session_state["rule_expert_messages"] == []
    assert at.session_state["rule_expert_session"] != session_id
    assert "Ask the rulebook" in _html_text(at)


def test_rule_expert_failure_keeps_message_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[str] = []

    def flaky_request(question: str, session_id: str, agentos: object) -> str:
        attempts.append(question)
        if len(attempts) == 1:
            raise runtime.AgentOSError("Could not reach AgentOS")
        return "Pass interference requires [rules.pdf pp. 8-9]."

    monkeypatch.setattr(runtime, "request_rule_expert", flaky_request)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    _button(at, "Ask the rulebook").click().run()
    session_id = at.session_state["rule_expert_session"]
    at.chat_input[0].set_value("When is pass interference called?").run()
    _wait_until(at, lambda: "error" in at.session_state["rule_expert_messages"][0])

    assert not at.exception
    messages = at.session_state["rule_expert_messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "When is pass interference called?"
    assert messages[0]["error"]["title"] == "Rule expert offline"
    assert "Rule expert offline" in _html_text(at)
    assert "Retry" in [button.label for button in at.button]

    _button(at, "Retry").click().run()
    _wait_until(at, lambda: len(at.session_state["rule_expert_messages"]) == 2)

    assert not at.exception
    messages = at.session_state["rule_expert_messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert "error" not in messages[0]
    assert messages[1]["role"] == "assistant"
    assert at.session_state["rule_expert_session"] == session_id
    assert attempts == ["When is pass interference called?", "When is pass interference called?"]
    assert '<span class="rp-citation">[rules.pdf pp. 8-9]</span>' in "\n".join(
        item.value for item in at.markdown
    )


def test_rule_expert_starter_chip_sends_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_request(question: str, session_id: str, agentos: object) -> str:
        calls.append(question)
        return "Answer."

    monkeypatch.setattr(runtime, "request_rule_expert", fake_request)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    _button(at, "Ask the rulebook").click().run()
    suggestion = RULE_EXPERT_SUGGESTIONS[0]
    _button(at, suggestion).click().run()
    _wait_until(at, lambda: len(at.session_state["rule_expert_messages"]) == 2)

    assert not at.exception
    assert calls == [suggestion]
    assert len(at.session_state["rule_expert_messages"]) == 2


def test_preset_question_groups_cover_common_questions() -> None:
    assert "Is this a touchdown?" in PRESET_QUESTIONS
    assert list(PRESET_QUESTION_GROUPS) == [
        "Penalty",
        "Scoring",
        "Catch",
        "Fumble",
        "First down",
    ]
    assert PRESET_QUESTIONS[0] == DEFAULT_QUESTION
    for questions in PRESET_QUESTION_GROUPS.values():
        assert len(questions) >= 2
