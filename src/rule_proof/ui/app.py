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
    RULE_EXPERT_SUGGESTIONS,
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
MODE_KEY = "mode"
MODE_CLIP = "Clip review"
MODE_RULE_EXPERT = "Rule expert"
CHAT_MESSAGES_KEY = "rule_expert_messages"
CHAT_SESSION_KEY = "rule_expert_session"
CHAT_PENDING_KEY = "rule_expert_pending"

_CSS_PATH = Path(__file__).parent / "assets" / "styles.css"


class _UploadedClip(Protocol):
    name: str
    type: str | None

    def getvalue(self) -> bytes: ...


def _init_state() -> None:
    st.session_state.setdefault(QUESTION_KEY, DEFAULT_QUESTION)
    st.session_state.setdefault(MODE_KEY, MODE_CLIP)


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


def _clip_window_key(clip_key: str) -> str:
    return f"clip_window:{clip_key}"


def _clip_duration(
    clip_key: str,
    current_clip: Path | None,
    uploaded: _UploadedClip | None,
) -> float | None:
    key = f"clip_duration:{clip_key}"
    cached = st.session_state.get(key)
    if isinstance(cached, (int, float)) and cached > 0:
        return float(cached)
    try:
        if current_clip is not None:
            duration = runtime.probe_clip_duration(current_clip)
        elif uploaded is not None:
            suffix = Path(uploaded.name).suffix.lower()
            duration = runtime.probe_uploaded_duration(uploaded.getvalue(), suffix)
        else:
            return None
    except (VideoProcessingError, OSError, ValueError) as exc:
        logger.warning("Could not read clip duration", exc_info=True)
        st.html(components.error_html(str(exc), title="Video error"))
        return None
    if duration <= 0:
        return None
    st.session_state[key] = duration
    return duration


def _clamp_window(start: float, end: float, duration: float) -> tuple[float, float]:
    span = min(0.1, duration)
    clamped_start = min(max(start, 0.0), max(0.0, duration - span))
    clamped_end = min(max(end, clamped_start + span), duration)
    return clamped_start, clamped_end


def _video_window(
    start_seconds: float,
    end_seconds: float | None,
) -> tuple[int, int | None]:
    start = int(start_seconds)
    if end_seconds is None:
        return start, None
    end = int(end_seconds)
    return start, end if end > start else start + 1


def _init_window_state(
    clip_key: str,
    duration: float,
    max_window_seconds: float,
) -> tuple[float, float]:
    key = _clip_window_key(clip_key)
    raw = st.session_state.get(key)
    if not (isinstance(raw, tuple) and len(raw) == 2):
        raw = (0.0, min(duration, max_window_seconds))
    start, end = _clamp_window(float(raw[0]), float(raw[1]), duration)
    st.session_state[key] = (start, end)
    return start, end


def _render_action_window(
    clip_key: str,
    duration: float,
    max_window_seconds: float,
) -> tuple[float, float | None, bool]:
    key = _clip_window_key(clip_key)
    slider_start, slider_end = st.slider(
        "Action window",
        min_value=0.0,
        max_value=duration,
        step=0.1,
        format="%.2fs",
        key=key,
        help=(
            f"Only frames inside this window are sent to the review. Max {max_window_seconds:g}s."
        ),
    )
    start, end = _clamp_window(float(slider_start), float(slider_end), duration)
    if end - start > max_window_seconds + 1e-6:
        st.html(
            components.error_html(
                f"Select an action window of {max_window_seconds:g} seconds or less.",
                title="Action window too long",
            )
        )
        return start, end, False
    return start, end if end < duration - 1e-6 else None, True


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


def _chat_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, runtime.AgentOSError):
        if "Could not reach" in str(exc):
            return (
                "Rule expert offline",
                "Could not reach the rule expert service. Make sure the backend is running "
                "and try again.",
            )
        return (
            "Rule expert failed",
            "The rule expert could not answer that question. Try again in a moment.",
        )
    if isinstance(exc, OpenAIError):
        return "LLM error", str(exc)
    if isinstance(exc, (ValueError, RuntimeError)):
        return "Rule expert error", str(exc)
    return "Rule expert error", str(exc)


def _start_new_chat() -> None:
    st.session_state[CHAT_MESSAGES_KEY] = []
    st.session_state[CHAT_SESSION_KEY] = runtime.new_chat_session_id()
    st.session_state.pop(CHAT_PENDING_KEY, None)


def _chat_session_id() -> str:
    session_id = st.session_state.get(CHAT_SESSION_KEY)
    if not isinstance(session_id, str) or not session_id:
        session_id = runtime.new_chat_session_id()
        st.session_state[CHAT_SESSION_KEY] = session_id
    return session_id


def _render_brand_and_mode(meta: str) -> None:
    brand_col, mode_col = st.columns([4.5, 1.65], vertical_alignment="center")
    with brand_col:
        st.html(components.brand_html(meta=meta, version=__version__))
    with mode_col, st.container(key="mode-switch"):
        st.segmented_control(
            "Mode",
            options=(MODE_CLIP, MODE_RULE_EXPERT),
            key=MODE_KEY,
            label_visibility="collapsed",
            width="stretch",
        )


def _render_chat_message(message: dict[str, str]) -> None:
    role = message.get("role")
    content = message.get("content", "")
    if role not in ("user", "assistant") or not content:
        return
    with st.chat_message(role):
        if role == "assistant":
            st.html(components.reason_html(content))
        else:
            st.markdown(content)


def _render_rule_expert_suggestions() -> None:
    st.caption("Try asking")
    with st.container(
        horizontal=True,
        wrap=True,
        gap="small",
        key="rule-expert-suggestions",
    ):
        for index, suggestion in enumerate(RULE_EXPERT_SUGGESTIONS):
            if st.button(
                suggestion,
                key=f"rule-expert-suggestion-{index}",
                size="small",
            ):
                st.session_state[CHAT_PENDING_KEY] = suggestion
                st.rerun()


def _render_rule_expert(agentos: AgentOSSettings) -> None:
    session_id = _chat_session_id()
    messages = st.session_state.setdefault(CHAT_MESSAGES_KEY, [])
    if not isinstance(messages, list):
        messages = []
        st.session_state[CHAT_MESSAGES_KEY] = messages

    st.html(components.rule_expert_hero_html())
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button(
            "New chat",
            key="new-chat",
            icon=":material/add:",
            on_click=_start_new_chat,
        )

    pending = st.session_state.pop(CHAT_PENDING_KEY, None)
    pending = pending.strip() or None if isinstance(pending, str) else None

    if pending is not None:
        messages.append({"role": "user", "content": pending})

    for message in messages:
        _render_chat_message(message)

    if not messages and pending is None:
        _render_rule_expert_suggestions()

    if pending is not None:
        with st.chat_message("assistant"):
            try:
                with st.spinner("Checking the rulebook..."):
                    reply = runtime.request_rule_expert(pending, session_id, agentos)
            except (runtime.AgentOSError, OpenAIError, ValueError, RuntimeError, OSError) as exc:
                logger.exception("Rule expert request failed")
                title, message = _chat_error(exc)
                st.html(components.error_html(message, title=title))
            else:
                messages.append({"role": "assistant", "content": reply})
                st.rerun()

    prompt = st.chat_input("Ask an NFL rulebook question")
    if prompt and prompt.strip():
        st.session_state[CHAT_PENDING_KEY] = prompt.strip()
        st.rerun()


def _render_clip_step(
    max_window_seconds: float,
) -> tuple[_UploadedClip | None, Path | None, float, float | None, bool]:
    st.html(
        components.step_header_html(
            "01",
            "Choose a clip",
            f"Upload one NFL clip and crop to the action window (max {max_window_seconds:g}s).",
        )
    )
    current = st.session_state.get(CLIP_PATH_KEY)
    current_clip = current if isinstance(current, Path) and current.is_file() else None
    if current_clip is not None:
        clip_key = f"path:{current_clip}"
        duration = _clip_duration(clip_key, current_clip, None)
        preview_start, preview_end = (
            _init_window_state(clip_key, duration, max_window_seconds)
            if duration is not None
            else (0.0, None)
        )
        video_start, video_end = _video_window(preview_start, preview_end)
        with st.container(key="clip-preview"):
            st.video(
                str(current_clip),
                format=runtime.video_mime_type(current_clip),
                start_time=video_start,
                end_time=video_end,
                alt=f"Preview of {current_clip.name}",
            )
            st.html(
                components.clip_meta_html(
                    current_clip.name,
                    current_clip.suffix,
                    current_clip.stat().st_size,
                )
            )
        start_seconds, end_seconds, window_valid = (
            _render_action_window(clip_key, duration, max_window_seconds)
            if duration is not None
            else (0.0, None, False)
        )
        st.button(
            "Replace clip",
            key="replace-clip",
            icon=":material/upload:",
            on_click=_clear_clip,
        )
        return None, current_clip, start_seconds, end_seconds, window_valid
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
        clip_key = f"upload:{uploaded.name}:{len(data)}"
        duration = _clip_duration(clip_key, None, uploaded)
        preview_start, preview_end = (
            _init_window_state(clip_key, duration, max_window_seconds)
            if duration is not None
            else (0.0, None)
        )
        video_start, video_end = _video_window(preview_start, preview_end)
        with st.container(key="clip-preview"):
            st.video(
                data,
                format=uploaded.type or "video/mp4",
                start_time=video_start,
                end_time=video_end,
                alt=f"Preview of {uploaded.name}",
            )
            st.html(
                components.clip_meta_html(
                    uploaded.name,
                    Path(uploaded.name).suffix,
                    len(data),
                )
            )
        start_seconds, end_seconds, window_valid = (
            _render_action_window(clip_key, duration, max_window_seconds)
            if duration is not None
            else (0.0, None, False)
        )
        return uploaded, None, start_seconds, end_seconds, window_valid
    return None, None, 0.0, None, False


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
    max_window_seconds: float,
) -> None:
    stored_error = st.session_state.pop(ERROR_KEY, None)
    if isinstance(stored_error, tuple) and len(stored_error) == 2:
        title, message = stored_error
        st.html(components.error_html(str(message), title=str(title)))
    with st.container(key="workbench"):
        (
            uploaded,
            current_clip,
            start_seconds,
            end_seconds,
            window_valid,
        ) = _render_clip_step(max_window_seconds)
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
            disabled=(uploaded is None and current_clip is None)
            or not question
            or not window_valid,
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
    st.session_state[PENDING_KEY] = runtime.PendingReview(
        question=question,
        clip_path=clip_path,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
    st.rerun()


def _run_pending_review(pending: runtime.PendingReview, agentos: AgentOSSettings) -> None:
    if st.session_state.get(RUNNING_KEY):
        return

    st.session_state[RUNNING_KEY] = True
    outcome: runtime.ReviewOutcome | None = None
    error: tuple[str, str] | None = None
    try:
        outcome = runtime.run_review(
            pending.question,
            pending.clip_path,
            agentos=agentos,
            start_seconds=pending.start_seconds,
            end_seconds=pending.end_seconds,
        )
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
        st.session_state[CLIP_PATH_KEY] = pending.clip_path
        st.session_state[QUESTION_KEY] = pending.question
        st.session_state[ERROR_KEY] = error or (
            "Review failed",
            "The review service returned no result. Try again in a moment.",
        )
        st.session_state[SCROLL_TOP_KEY] = True
        st.rerun()
        return

    st.session_state[RESULT_KEY] = outcome
    st.session_state[CLIP_PATH_KEY] = pending.clip_path
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[SCROLL_TOP_KEY] = True
    st.rerun()


def _render_loading(pending: runtime.PendingReview, agentos: AgentOSSettings) -> None:
    st.html(components.brand_html(meta="NFL rulebook clip review", version=__version__))
    with st.container(key="loading-view"):
        st.html(
            components.loading_html(
                clip_name=pending.clip_path.name,
                question=pending.question,
            ),
            unsafe_allow_javascript=True,
        )
    _run_pending_review(pending, agentos)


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
        video_start, video_end = _video_window(
            outcome.start_seconds,
            outcome.end_seconds,
        )
        with st.container(key="clip-preview"):
            st.video(
                str(outcome.clip_path),
                format=runtime.video_mime_type(outcome.clip_path),
                start_time=video_start,
                end_time=video_end,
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
    valid_pending = pending if isinstance(pending, runtime.PendingReview) else None
    with st.container(key="page"):
        outcome = st.session_state.get(RESULT_KEY)
        if valid_pending is not None:
            _render_loading(valid_pending, settings.agentos)
        elif isinstance(outcome, runtime.ReviewOutcome):
            _render_results(outcome, scroll_top=scroll_top)
        else:
            mode = st.session_state.get(MODE_KEY, MODE_CLIP)
            if mode == MODE_RULE_EXPERT:
                _render_brand_and_mode("NFL rulebook rule expert")
                _render_rule_expert(settings.agentos)
            else:
                _render_brand_and_mode("NFL rulebook clip review")
                st.html(components.hero_html())
                _render_form(
                    settings.retrieval,
                    settings.agentos,
                    settings.video.max_window_seconds,
                )
            if scroll_top:
                st.html(components.scroll_to_top_html(), unsafe_allow_javascript=True)


main()
