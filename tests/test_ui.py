from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from rule_proof.agents.models import ClipVerdict
from rule_proof.services.video_processor import (
    SelectedFrame,
    VideoProcessingError,
    VideoSettings,
)
from rule_proof.settings import RetrievalSettings, Settings
from rule_proof.ui import components, runtime
from rule_proof.ui.presets import DEFAULT_QUESTION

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


def test_gallery_html_renders_timestamped_frames() -> None:
    thumbnail = runtime.FrameThumbnail(
        timestamp=0.5,
        data_url="data:image/jpeg;base64,abc",
    )

    rendered = components.gallery_html((thumbnail,))

    assert "data:image/jpeg;base64,abc" in rendered
    assert "0.50s" in rendered
    assert 'alt="Selected clip frame at 0.50s"' in rendered
    assert "No evidence frames" in components.gallery_html(())


def test_brand_and_verdict_icons_are_img_data_uris() -> None:
    brand = components.brand_html(meta="Clip review", version="0.1.0")
    verdict = components.verdict_html("Penalty", "Was there a foul?")

    assert '<img src="data:image/svg+xml;base64,' in brand
    assert "<svg" not in brand
    assert '<span class="rp-version">v0.1.0</span>' in brand
    assert '<img src="data:image/svg+xml;base64,' in verdict
    assert "<svg" not in verdict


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


def test_report_markdown_includes_verdict_reason_citations_and_frames() -> None:
    report = components.report_markdown(
        question="Was there a foul?",
        verdict="Penalty",
        reason="Contact to the head [rules.pdf p. 12].",
        clip_name="clip1.mp4",
        frame_timestamps=[0.0, 1.25],
    )

    assert "# rule-proof NFL review" in report
    assert "- Rulebook: NFL rulebook" in report
    assert "- Question: Was there a foul?" in report
    assert "- Verdict: **Penalty**" in report
    assert "## Reasoning" in report
    assert "## Cited pages" in report
    assert "- rules.pdf p. 12" in report
    assert "## Evidence frames" in report
    assert "- 0.00s" in report
    assert "- 1.25s" in report


def test_save_uploaded_clip_sanitizes_name_and_writes_bytes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    path = runtime.save_uploaded_clip("../../My Clip (1).mp4", b"clip-bytes", settings, "review-1")

    assert path == tmp_path / "uploads" / "review-1" / "My_Clip_1.mp4"
    assert path.read_bytes() == b"clip-bytes"


def test_save_uploaded_clip_rejects_bad_input(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(ValueError, match="Unsupported video format"):
        runtime.save_uploaded_clip("clip.avi", b"clip", settings, "review-1")
    with pytest.raises(ValueError, match="empty"):
        runtime.save_uploaded_clip("clip.mp4", b"", settings, "review-1")


class _FakeReviewService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[SelectedFrame]]] = []

    def review(self, question: str, frames: list[SelectedFrame]) -> ClipVerdict:
        self.calls.append((question, frames))
        return ClipVerdict(
            verdict="Penalty",
            reason="Forcible contact [rules.pdf p. 12].",
        )


def test_run_review_reports_progress_and_builds_thumbnails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    frame_path = tmp_path / "frame.jpg"
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    image[:, :] = (30, 120, 220)
    cv2.imwrite(str(frame_path), image)
    frames = [SelectedFrame(index=0, timestamp=1.25, path=frame_path)]
    seen_dirs: list[Path] = []

    def fake_select(
        source: Path,
        output_dir: Path,
        video_settings: VideoSettings,
    ) -> list[SelectedFrame]:
        assert source == clip_path
        assert video_settings == settings.video
        seen_dirs.append(output_dir)
        return frames

    monkeypatch.setattr(runtime, "select_major_frames", fake_select)
    service = _FakeReviewService()
    progress: list[str] = []

    outcome = runtime.run_review(
        "Was there a foul?",
        clip_path,
        settings=settings,
        service=service,
        review_id="review-1",
        on_progress=progress.append,
    )

    assert seen_dirs == [tmp_path / "frames" / "review-1"]
    assert service.calls == [("Was there a foul?", frames)]
    assert len(progress) == 3
    assert outcome.verdict.verdict == "Penalty"
    assert outcome.question == "Was there a foul?"
    assert outcome.clip_path == clip_path
    assert outcome.frames == tuple(frames)
    assert len(outcome.thumbnails) == 1
    assert outcome.thumbnails[0].timestamp == 1.25
    assert outcome.thumbnails[0].data_url.startswith("data:image/jpeg;base64,")


def test_run_review_raises_when_no_frames_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    monkeypatch.setattr(runtime, "select_major_frames", lambda *_: [])

    with pytest.raises(VideoProcessingError, match="No key frames"):
        runtime.run_review(
            "Was there a foul?",
            clip_path,
            settings=settings,
            service=_FakeReviewService(),
            review_id="review-1",
        )


def test_app_renders_landing_state_and_validates_empty_upload() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    assert at.text_area[0].value == DEFAULT_QUESTION
    assert at.pills[0].label == "Preset questions"
    assert at.button[0].label == "Review clip"

    at.run()
    at.button[0].click().run()
    assert not at.exception


def test_preset_pill_fills_question_and_custom_edit_clears_preset() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    at.pills[0].set_value("Was this a hip-drop tackle?").run()
    assert at.text_area[0].value == "Was this a hip-drop tackle?"

    at.text_area[0].set_value("Was the receiver defenseless?").run()
    assert at.text_area[0].value == "Was the receiver defenseless?"
    assert at.pills[0].value is None
    assert not at.exception
