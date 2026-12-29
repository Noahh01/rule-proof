import logging
from pathlib import Path
from typing import Protocol

import streamlit as st
from openai import OpenAIError

from rule_proof import __version__
from rule_proof.retrieval.service import NoRulebookResultsError
from rule_proof.services.video_processor import VideoProcessingError
from rule_proof.settings import AgentOSSettings, RetrievalSettings
from rule_proof.ui import components, runtime
from rule_proof.ui.presets import (
    DEFAULT_QUESTION,
    PRESET_QUESTIONS,
    VIDEO_TYPES,
)

logger = logging.getLogger(__name__)

RESULT_KEY = "review_result"
QUESTION_KEY = "review_question"
CLIP_PATH_KEY = "current_clip"
UPLOAD_KEY = "uploaded_clip"
SCROLL_TOP_KEY = "scroll_top_next"
PENDING_KEY = "pending_review"
RUNNING_KEY = "review_running"
ERROR_KEY = "review_error"

_CSS_PATH = Path(__file__).parent / "assets" / "styles.css"


class _UploadedClip(Protocol):
    name: str
    type: str | None

    def getvalue(self) -> bytes: ...


def _init_state() -> None:
    st.session_state.setdefault(QUESTION_KEY, DEFAULT_QUESTION)


def _start_new_report() -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(CLIP_PATH_KEY, None)
    st.session_state.pop(PENDING_KEY, None)
    st.session_state.pop(RUNNING_KEY, None)
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[QUESTION_KEY] = DEFAULT_QUESTION
    st.session_state[SCROLL_TOP_KEY] = True


def _clear_clip() -> None:
    st.session_state.pop(CLIP_PATH_KEY, None)


def _review_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, NoRulebookResultsError):
        return "No rulebook match", "No matching rulebook passages were found for this clip."
    if isinstance(exc, runtime.AgentOSError):
        if "Could not reach" in str(exc):
            return (
                "Review service offline",
                "Could not reach the review service. Make sure the backend is running and "
                "try again.",
            )
        return (
            "Review failed",
            "The review service could not complete this clip. Try again in a moment.",
        )
    if isinstance(exc, (VideoProcessingError, FileNotFoundError)):
        return "Video error", str(exc)
    if isinstance(exc, OpenAIError):
        return "LLM error", str(exc)
    if isinstance(exc, ValueError):
        return "Could not complete review", str(exc)
    if isinstance(exc, RuntimeError):
        return "LLM error", str(exc)
    return "File error", str(exc)


def _render_clip_step() -> tuple[_UploadedClip | None, Path | None]:
    st.html(
        components.step_header_html(
            "01",
            "Choose a clip",
            "Upload one NFL clip. The backend samples evidence frames across the clip.",
        )
    )
    current = st.session_state.get(CLIP_PATH_KEY)
    current_clip = current if isinstance(current, Path) and current.is_file() else None
    if current_clip is not None:
        with st.container(key="clip-preview"):
            st.video(
                str(current_clip),
                format=runtime.video_mime_type(current_clip),
                alt=f"Preview of {current_clip.name}",
            )
            st.html(
                components.clip_meta_html(
                    current_clip.name,
                    current_clip.suffix,
                    current_clip.stat().st_size,
                )
            )
        st.button(
            "Replace clip",
            key="replace-clip",
            icon=":material/upload:",
            on_click=_clear_clip,
        )
        return None, current_clip
    with st.container(key="clip-upload"):
        uploaded = st.file_uploader(
            "Upload one clip",
            type=list(VIDEO_TYPES),
            accept_multiple_files=False,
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
    return uploaded, None


def _render_question_step() -> None:
    st.html(
        components.step_header_html(
            "02",
            "Pick a question",
            "Choose what the review should check. The review checks the clip's visible "
            "facts against the NFL rulebook.",
        )
    )
    st.pills(
        "Preset questions",
        PRESET_QUESTIONS,
        key=QUESTION_KEY,
        wrap=True,
    )


def _render_form(
    retrieval: RetrievalSettings,
    agentos: AgentOSSettings,
) -> None:
    stored_error = st.session_state.pop(ERROR_KEY, None)
    if isinstance(stored_error, tuple) and len(stored_error) == 2:
        title, message = stored_error
        st.html(components.error_html(str(message), title=str(title)))
    with st.container(key="workbench"):
        uploaded, current_clip = _render_clip_step()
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
        question = str(st.session_state.get(QUESTION_KEY) or "").strip()
        analyze = st.button(
            "Review clip",
            key="review-button",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            disabled=(uploaded is None and current_clip is None) or not question,
        )

    error_slot = st.empty()
    if not analyze:
        return

    if uploaded is not None:
        review_id = runtime.new_review_id()
        try:
            clip_path = runtime.save_uploaded_clip(
                uploaded.name,
                uploaded.getvalue(),
                retrieval,
                review_id,
            )
        except (OSError, ValueError) as exc:
            logger.exception("Could not save uploaded clip")
            with error_slot:
                st.html(components.error_html(str(exc), title="Could not save clip"))
            return
    elif current_clip is not None:
        clip_path = current_clip
    else:
        with error_slot:
            st.html(components.error_html("Upload a clip to review.", title="Missing clip"))
        return

    st.session_state[CLIP_PATH_KEY] = clip_path
    st.session_state[PENDING_KEY] = (question, clip_path)
    st.rerun()


def _run_pending_review(question: str, clip_path: Path, agentos: AgentOSSettings) -> None:
    if st.session_state.get(RUNNING_KEY):
        return

    st.session_state[RUNNING_KEY] = True
    outcome: runtime.ReviewOutcome | None = None
    error: tuple[str, str] | None = None
    try:
        outcome = runtime.run_review(question, clip_path, agentos=agentos)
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
        error = _review_error(exc)
    finally:
        st.session_state.pop(RUNNING_KEY, None)

    st.session_state.pop(PENDING_KEY, None)
    if error is not None or outcome is None:
        st.session_state[CLIP_PATH_KEY] = clip_path
        st.session_state[QUESTION_KEY] = question
        st.session_state[ERROR_KEY] = error or (
            "Review failed",
            "The review service returned no result. Try again in a moment.",
        )
        st.session_state[SCROLL_TOP_KEY] = True
        st.rerun()
        return

    st.session_state[RESULT_KEY] = outcome
    st.session_state[CLIP_PATH_KEY] = clip_path
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[SCROLL_TOP_KEY] = True
    st.rerun()


def _render_loading(question: str, clip_path: Path, agentos: AgentOSSettings) -> None:
    st.html(components.brand_html(meta="NFL rulebook clip review", version=__version__))
    with st.container(key="loading-view"):
        st.html(
            components.loading_html(clip_name=clip_path.name, question=question),
            unsafe_allow_javascript=True,
        )
    _run_pending_review(question, clip_path, agentos)


def _render_results(outcome: runtime.ReviewOutcome, *, scroll_top: bool = False) -> None:
    header_col, action_col = st.columns([4.5, 1.25], vertical_alignment="center")
    with header_col:
        st.html(components.brand_html(meta="NFL rulebook review", version=__version__))
    with action_col:
        if st.button("New report", key="new-report", icon=":material/add:", width="stretch"):
            _start_new_report()
            st.rerun()

    st.html(components.verdict_html(outcome.verdict.verdict, outcome.question))
    st.html(components.section_header_html("Reasoning", "NFL rulebook pages it relies on"))
    st.html(components.rule_panel_html(outcome.verdict.reason))
    frame_count = len(outcome.frames)
    frame_label = "frame" if frame_count == 1 else "frames"
    with st.expander(
        f"Evidence: {frame_count} sampled {frame_label}",
        icon=":material/movie:",
        expanded=False,
        key="evidence-expander",
    ):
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
        st.html(components.carousel_html(outcome.frames))
    st.download_button(
        "Download report",
        data=components.report_html(
            question=outcome.question,
            verdict=outcome.verdict.verdict,
            reason=outcome.verdict.reason,
            clip_name=outcome.clip_path.name,
            frames=outcome.frames,
            version=__version__,
        ),
        file_name=f"rule-proof-{outcome.clip_path.stem}.html",
        mime="text/html",
        icon=":material/download:",
        key="download-report",
        width="stretch",
    )
    if scroll_top:
        st.html(components.scroll_to_top_html(), unsafe_allow_javascript=True)


def main() -> None:
    """Render the rule-proof Streamlit app."""
    st.set_page_config(
        page_title="Rule Proof",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html(_CSS_PATH)
    _init_state()
    settings = runtime.get_settings()
    scroll_top = bool(st.session_state.pop(SCROLL_TOP_KEY, False))
    pending = st.session_state.get(PENDING_KEY)
    valid_pending: tuple[str, Path] | None = None
    if (
        isinstance(pending, tuple)
        and len(pending) == 2
        and isinstance(pending[0], str)
        and isinstance(pending[1], Path)
    ):
        valid_pending = pending
    with st.container(key="page"):
        outcome = st.session_state.get(RESULT_KEY)
        if valid_pending is not None:
            _render_loading(valid_pending[0], valid_pending[1], settings.agentos)
        elif isinstance(outcome, runtime.ReviewOutcome):
            _render_results(outcome, scroll_top=scroll_top)
        else:
            st.html(components.brand_html(meta="NFL rulebook clip review", version=__version__))
            st.html(components.hero_html())
            _render_form(settings.retrieval, settings.agentos)
            if scroll_top:
                st.html(components.scroll_to_top_html(), unsafe_allow_javascript=True)


main()
