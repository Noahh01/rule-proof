import logging
from pathlib import Path
from typing import Protocol

import streamlit as st
from openai import OpenAIError

from rule_proof import __version__
from rule_proof.retrieval.service import NoRulebookResultsError
from rule_proof.services.video_processor import VideoProcessingError
from rule_proof.settings import Settings
from rule_proof.ui import components, runtime
from rule_proof.ui.presets import (
    DEFAULT_QUESTION,
    PRESET_QUESTIONS,
    VIDEO_TYPES,
)

logger = logging.getLogger(__name__)

RESULT_KEY = "review_result"
QUESTION_KEY = "review_question"
PRESET_KEY = "preset_question"
UPLOAD_KEY = "uploaded_clip"

_CSS_PATH = Path(__file__).parent / "assets" / "styles.css"


class _UploadedClip(Protocol):
    name: str
    type: str | None

    def getvalue(self) -> bytes: ...


def _init_state() -> None:
    st.session_state.setdefault(QUESTION_KEY, DEFAULT_QUESTION)


def _apply_preset() -> None:
    selected = st.session_state.get(PRESET_KEY)
    if isinstance(selected, str) and selected:
        st.session_state[QUESTION_KEY] = selected


def _clear_preset() -> None:
    st.session_state[PRESET_KEY] = None


def _start_new_review() -> None:
    outcome = st.session_state.pop(RESULT_KEY, None)
    if isinstance(outcome, runtime.ReviewOutcome):
        st.session_state[QUESTION_KEY] = outcome.question
    st.session_state[PRESET_KEY] = None


def _review_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, NoRulebookResultsError):
        return "No rulebook match", "No matching rulebook passages were found for this clip."
    if isinstance(exc, (VideoProcessingError, FileNotFoundError)):
        return "Video error", str(exc)
    if isinstance(exc, OpenAIError):
        return "LLM error", str(exc)
    if isinstance(exc, ValueError):
        return "Could not complete review", str(exc)
    if isinstance(exc, RuntimeError):
        return "LLM error", str(exc)
    return "File error", str(exc)


def _render_clip_step() -> _UploadedClip | None:
    st.html(
        components.step_header_html(
            "01",
            "Choose a clip",
            "Upload an NFL clip. Key frames are picked locally from moments with the most motion.",
        )
    )
    uploaded = st.file_uploader(
        "Upload a clip",
        type=list(VIDEO_TYPES),
        key=UPLOAD_KEY,
        label_visibility="collapsed",
    )
    if uploaded is not None:
        data = uploaded.getvalue()
        with st.container(key="clip-preview"):
            st.video(
                data,
                format=uploaded.type or "video/mp4",
                alt=f"Preview of {uploaded.name}",
            )
            st.html(
                components.clip_meta_html(
                    uploaded.name,
                    Path(uploaded.name).suffix,
                    len(data),
                )
            )
    return uploaded


def _render_question_step() -> None:
    st.html(
        components.step_header_html(
            "02",
            "Ask your question",
            "Pick a preset or write your own. The review checks the clip's visible facts "
            "against the NFL rulebook.",
        )
    )
    st.pills(
        "Preset questions",
        PRESET_QUESTIONS,
        key=PRESET_KEY,
        on_change=_apply_preset,
        wrap=True,
    )
    st.text_area(
        "Your question",
        key=QUESTION_KEY,
        on_change=_clear_preset,
        height=110,
    )


def _render_form(settings: Settings) -> None:
    with st.container(key="workbench"):
        uploaded = _render_clip_step()
        st.html(components.divider_html())
        _render_question_step()
        st.html(components.divider_html())
        st.html(
            components.step_header_html(
                "03",
                "Run the review",
                "The clip is observed, relevant NFL rulebook passages are retrieved, and "
                "the verdict cites the pages it uses.",
            )
        )
        analyze = st.button(
            "Review clip",
            key="review-button",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    if not analyze:
        return

    question = str(st.session_state.get(QUESTION_KEY, "")).strip()
    if not question:
        st.html(
            components.error_html(
                "Enter a question or choose a preset.",
                title="Missing question",
            )
        )
        return
    if uploaded is None:
        st.html(components.error_html("Upload a clip to review.", title="Missing clip"))
        return

    review_id = runtime.new_review_id()
    try:
        clip_path = runtime.save_uploaded_clip(
            uploaded.name,
            uploaded.getvalue(),
            settings,
            review_id,
        )
    except (OSError, ValueError) as exc:
        logger.exception("Could not save uploaded clip")
        st.html(components.error_html(str(exc), title="Could not save clip"))
        return

    service = runtime.get_review_service()
    try:
        with st.status("Reviewing clip", expanded=True, type="step") as status:

            def write_progress(message: str) -> None:
                status.write(message)

            outcome = runtime.run_review(
                question,
                clip_path,
                settings=settings,
                service=service,
                review_id=review_id,
                on_progress=write_progress,
            )
            status.update(label="Review complete", state="complete", expanded=False)
    except (
        NoRulebookResultsError,
        VideoProcessingError,
        FileNotFoundError,
        OpenAIError,
        ValueError,
        RuntimeError,
        OSError,
    ) as exc:
        logger.exception("Clip review failed")
        title, message = _review_error(exc)
        st.html(components.error_html(message, title=title))
        return

    st.session_state[RESULT_KEY] = outcome
    st.rerun()


def _render_results(outcome: runtime.ReviewOutcome) -> None:
    header_col, action_col = st.columns([4.5, 1.25], vertical_alignment="center")
    with header_col:
        st.html(components.brand_html(meta="NFL rulebook review", version=__version__))
    with action_col:
        if st.button("New review", key="new-review", icon=":material/add:", width="stretch"):
            _start_new_review()
            st.rerun()

    st.html(components.verdict_html(outcome.verdict.verdict, outcome.question))
    st.html(
        components.section_header_html(
            "Evidence",
            f"{len(outcome.thumbnails)} selected frames",
        )
    )
    with st.container(key="clip-preview"):
        st.video(
            str(outcome.clip_path),
            format=runtime.video_mime_type(outcome.clip_path),
            alt=f"Clip being reviewed: {outcome.clip_path.name}",
        )
        st.html(
            components.clip_meta_html(
                outcome.clip_path.name,
                outcome.clip_path.suffix,
                outcome.clip_path.stat().st_size,
            )
        )
    st.html(components.gallery_html(outcome.thumbnails))
    st.html(components.section_header_html("Reasoning", "NFL rulebook pages it relies on"))
    st.html(components.rule_panel_html(outcome.verdict.reason))
    st.download_button(
        "Download report",
        data=components.report_markdown(
            question=outcome.question,
            verdict=outcome.verdict.verdict,
            reason=outcome.verdict.reason,
            clip_name=outcome.clip_path.name,
            frame_timestamps=[frame.timestamp for frame in outcome.frames],
        ),
        file_name=f"rule-proof-{outcome.clip_path.stem}.md",
        mime="text/markdown",
        icon=":material/download:",
        key="download-report",
        width="stretch",
    )


def main() -> None:
    """Render the rule-proof Streamlit app."""
    st.set_page_config(
        page_title="rule-proof — NFL rulebook review",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html(_CSS_PATH)
    _init_state()
    settings = runtime.get_settings()
    with st.container(key="page"):
        outcome = st.session_state.get(RESULT_KEY)
        if isinstance(outcome, runtime.ReviewOutcome):
            _render_results(outcome)
        else:
            st.html(components.brand_html(meta="NFL rulebook clip review", version=__version__))
            st.html(components.hero_html())
            _render_form(settings)


main()
