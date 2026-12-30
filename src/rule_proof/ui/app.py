import logging
from datetime import datetime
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
    PENALTY_VISIBLE_COUNT,
    PRESET_QUESTION_GROUPS,
    PRESET_QUESTIONS,
    RULE_EXPERT_SUGGESTIONS,
    VIDEO_TYPES,
)

logger = logging.getLogger(__name__)

RESULT_KEY = "review_result"
QUESTION_KEY = "review_question"
PRESET_WIDGET_PREFIX = "preset_question:"
PENALTY_MORE_WIDGET_KEY = "preset_question:Penalty:more"
PENALTY_EXPANDED_KEY = "preset_question_penalty_expanded"
CLIP_PATH_KEY = "current_clip"
UPLOAD_KEY = "uploaded_clip"
SCROLL_TOP_KEY = "scroll_top_next"
PENDING_KEY = "pending_review"
RUNNING_KEY = "review_running"
ERROR_KEY = "review_error"
VIEW_KEY = "view"
VIEW_LANDING = "landing"
VIEW_CLIP = "clip"
VIEW_RULE_EXPERT = "rule_expert"
WIZARD_STEP_KEY = "wizard_step"
STEP_CLIP = 1
STEP_QUESTION = 2
STEP_REVIEW = 3
STEP_RESULT = 4
WIZARD_WINDOW_KEY = "wizard_window"
WIZARD_DURATION_KEY = "wizard_duration"
CHAT_MESSAGES_KEY = "rule_expert_messages"
CHAT_SESSION_KEY = "rule_expert_session"
CHAT_PENDING_KEY = "rule_expert_pending"
CHAT_PENDING_TS_KEY = "rule_expert_pending_ts"
CHAT_RETRY_KEY = "rule_expert_retry"

_CSS_PATH = Path(__file__).parent / "assets" / "styles.css"


class _UploadedClip(Protocol):
    name: str
    type: str | None

    def getvalue(self) -> bytes: ...


def _init_state() -> None:
    st.session_state.setdefault(QUESTION_KEY, DEFAULT_QUESTION)
    st.session_state.setdefault(VIEW_KEY, VIEW_LANDING)
    st.session_state.setdefault(WIZARD_STEP_KEY, STEP_CLIP)


def _go_home() -> None:
    st.session_state[VIEW_KEY] = VIEW_LANDING
    st.session_state[SCROLL_TOP_KEY] = True


def _open_mode(view: str) -> None:
    st.session_state[VIEW_KEY] = view
    st.session_state[SCROLL_TOP_KEY] = True


def _preset_widget_key(group: str) -> str:
    return f"{PRESET_WIDGET_PREFIX}{group}"


def _preset_widget_keys() -> tuple[str, ...]:
    keys = tuple(_preset_widget_key(group) for group in PRESET_QUESTION_GROUPS)
    return (*keys, PENALTY_MORE_WIDGET_KEY)


def _clear_question_widget_keys() -> None:
    for key in _preset_widget_keys():
        st.session_state.pop(key, None)


def _restore_question_inputs(question: str) -> None:
    st.session_state[QUESTION_KEY] = question if question in PRESET_QUESTIONS else DEFAULT_QUESTION
    _clear_question_widget_keys()


def _reset_question_state() -> None:
    st.session_state[QUESTION_KEY] = DEFAULT_QUESTION
    st.session_state.pop(PENALTY_EXPANDED_KEY, None)
    _clear_question_widget_keys()


def _on_preset_change(widget_key: str) -> None:
    value = st.session_state.get(widget_key)
    if not isinstance(value, str) or not value:
        return
    st.session_state[QUESTION_KEY] = value
    for key in _preset_widget_keys():
        if key != widget_key:
            st.session_state.pop(key, None)


def _start_new_review() -> None:
    for key in (
        RESULT_KEY,
        CLIP_PATH_KEY,
        UPLOAD_KEY,
        PENDING_KEY,
        RUNNING_KEY,
        ERROR_KEY,
        WIZARD_WINDOW_KEY,
        WIZARD_DURATION_KEY,
    ):
        st.session_state.pop(key, None)
    _reset_question_state()
    st.session_state[WIZARD_STEP_KEY] = STEP_CLIP
    st.session_state[VIEW_KEY] = VIEW_CLIP
    st.session_state[SCROLL_TOP_KEY] = True


def _edit_question() -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(ERROR_KEY, None)
    _clear_question_widget_keys()
    st.session_state[WIZARD_STEP_KEY] = STEP_QUESTION
    st.session_state[VIEW_KEY] = VIEW_CLIP
    st.session_state[SCROLL_TOP_KEY] = True


def _back_to_clip() -> None:
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[WIZARD_STEP_KEY] = STEP_CLIP
    st.session_state[SCROLL_TOP_KEY] = True


def _set_window(clip_key: str, start: float, end: float) -> None:
    st.session_state[_clip_window_key(clip_key)] = (float(start), float(end))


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
) -> tuple[float, float, bool]:
    key = _clip_window_key(clip_key)
    slider_start, slider_end = st.slider(
        "Action window",
        min_value=0.0,
        max_value=float(duration),
        step=0.1,
        format="%.1fs",
        key=key,
        help=(
            f"Only frames inside this window are sent to the review. Max {max_window_seconds:g}s."
        ),
    )
    start, end = _clamp_window(float(slider_start), float(slider_end), duration)
    st.html(components.window_summary_html(start, end, duration))
    if end - start > max_window_seconds + 1e-6:
        st.html(
            components.error_html(
                f"Select an action window of {max_window_seconds:g} seconds or less.",
                title="Action window too long",
            )
        )
        return start, end, False
    return start, end, True


def _probe_duration(clip_path: Path) -> float | None:
    try:
        duration = runtime.probe_clip_duration(clip_path)
    except VideoProcessingError, OSError, ValueError:
        logger.warning("Could not read clip duration", exc_info=True)
        return None
    return duration if duration > 0 else None


def _wizard_window(clip_path: Path) -> tuple[float, float, float] | None:
    stored = st.session_state.get(WIZARD_WINDOW_KEY)
    duration = st.session_state.get(WIZARD_DURATION_KEY)
    if (
        isinstance(stored, tuple)
        and len(stored) == 2
        and isinstance(duration, (int, float))
        and duration > 0
    ):
        start, end = _clamp_window(float(stored[0]), float(stored[1]), float(duration))
        return start, end, float(duration)
    probed = _probe_duration(clip_path)
    if probed is None:
        return None
    raw = st.session_state.get(_clip_window_key(f"path:{clip_path}"))
    if isinstance(raw, tuple) and len(raw) == 2:
        start, end = _clamp_window(float(raw[0]), float(raw[1]), probed)
    else:
        start, end = 0.0, probed
    st.session_state[WIZARD_WINDOW_KEY] = (start, end)
    st.session_state[WIZARD_DURATION_KEY] = probed
    return start, end, probed


def _outcome_window(outcome: runtime.ReviewOutcome) -> tuple[float, float, float]:
    stored = st.session_state.get(WIZARD_WINDOW_KEY)
    duration = st.session_state.get(WIZARD_DURATION_KEY)
    if (
        isinstance(stored, tuple)
        and len(stored) == 2
        and isinstance(duration, (int, float))
        and duration > 0
    ):
        start, end = _clamp_window(float(stored[0]), float(stored[1]), float(duration))
        return start, end, float(duration)
    duration_value = _probe_duration(outcome.clip_path)
    if duration_value is None:
        end = outcome.end_seconds if outcome.end_seconds is not None else outcome.start_seconds
        duration_value = max(float(end), outcome.start_seconds + 0.1)
    end_value = float(outcome.end_seconds) if outcome.end_seconds is not None else duration_value
    start, end = _clamp_window(outcome.start_seconds, end_value, duration_value)
    st.session_state[WIZARD_WINDOW_KEY] = (start, end)
    st.session_state[WIZARD_DURATION_KEY] = duration_value
    return start, end, duration_value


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


def _now_label() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def _start_new_chat() -> None:
    st.session_state[CHAT_MESSAGES_KEY] = []
    st.session_state[CHAT_SESSION_KEY] = runtime.new_chat_session_id()
    st.session_state.pop(CHAT_PENDING_KEY, None)
    st.session_state.pop(CHAT_PENDING_TS_KEY, None)
    st.session_state.pop(CHAT_RETRY_KEY, None)


def _chat_session_id() -> str:
    session_id = st.session_state.get(CHAT_SESSION_KEY)
    if not isinstance(session_id, str) or not session_id:
        session_id = runtime.new_chat_session_id()
        st.session_state[CHAT_SESSION_KEY] = session_id
    return session_id


def _chat_messages() -> list[dict[str, object]]:
    messages = st.session_state.get(CHAT_MESSAGES_KEY)
    if not isinstance(messages, list):
        messages = []
        st.session_state[CHAT_MESSAGES_KEY] = messages
    return messages


def _mark_last_user_error(title: str, message: str) -> None:
    messages = _chat_messages()
    for entry in reversed(messages):
        if isinstance(entry, dict) and entry.get("role") == "user":
            entry["error"] = {"title": title, "message": message}
            return


def _retry_message(index: int) -> None:
    messages = st.session_state.get(CHAT_MESSAGES_KEY)
    if not isinstance(messages, list) or not 0 <= index < len(messages):
        return
    message = messages[index]
    if not isinstance(message, dict) or message.get("role") != "user":
        return
    content = str(message.get("content", "")).strip()
    if not content:
        return
    message.pop("error", None)
    st.session_state[CHAT_PENDING_KEY] = content
    st.session_state[CHAT_PENDING_TS_KEY] = str(message.get("timestamp") or _now_label())
    st.session_state[CHAT_RETRY_KEY] = True


def _render_app_bar(view: str) -> None:
    with st.container(
        key="app-bar",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        wrap=True,
        gap="small",
    ):
        st.button("rule-proof", key="brand-home", type="tertiary", on_click=_go_home)
        if view != VIEW_LANDING:
            st.button("Back to modes", key="all-modes", type="tertiary", on_click=_go_home)


def _render_landing() -> None:
    with st.container(key="landing"):
        st.html(components.landing_intro_html())
        st.html(components.landing_facts_html())
        with st.container(key="mode-cards"):
            clip_col, expert_col = st.columns(2, gap="medium")
            with clip_col, st.container(key="mode-clip-card"):
                st.html(
                    components.mode_card_html(
                        kind="clip",
                        title="Evaluate your clips",
                        description=(
                            "Upload a play, crop the action window, get a cited verdict with "
                            "evidence frames."
                        ),
                        tags=(
                            "Penalties",
                            "Catches",
                            "Fumbles",
                            "Touchdowns",
                            "First downs",
                        ),
                    )
                )
                st.button(
                    "Evaluate a clip",
                    key="choose-clip",
                    type="primary",
                    on_click=_open_mode,
                    args=(VIEW_CLIP,),
                )
            with expert_col, st.container(key="mode-rule-expert-card"):
                st.html(
                    components.mode_card_html(
                        kind="rule_expert",
                        title="Chat with the rule expert",
                        description=(
                            "Ask any NFL rule question and get an answer with rulebook citations."
                        ),
                        tags=(
                            "Definitions",
                            "Exceptions",
                            "Penalties",
                            "Required elements",
                        ),
                    )
                )
                st.button(
                    "Ask the rulebook",
                    key="choose-rule-expert",
                    on_click=_open_mode,
                    args=(VIEW_RULE_EXPERT,),
                )


def _render_chat_message(index: int, message: dict[str, object]) -> None:
    role = message.get("role")
    content = message.get("content")
    if role not in ("user", "assistant") or not isinstance(content, str) or not content:
        return
    timestamp = str(message.get("timestamp") or "")
    if role == "user":
        with st.container(key=f"chat-user-{index}"):
            st.html(components.chat_role_label_html("user", timestamp))
            st.html(components.user_message_html(content))
        error = message.get("error")
        if isinstance(error, dict):
            with st.container(key=f"chat-error-{index}"):
                st.html(
                    components.error_html(
                        str(error.get("message", "")),
                        title=str(error.get("title", "Rule expert error")),
                    )
                )
                st.button(
                    "Retry",
                    key=f"retry-message-{index}",
                    on_click=_retry_message,
                    args=(index,),
                )
    else:
        with st.container(key=f"chat-assistant-{index}"):
            st.html(components.chat_role_label_html("assistant", timestamp))
            st.markdown(components.answer_markdown(content), unsafe_allow_html=True)
            sources = components.chat_sources_html(content)
            if sources:
                st.html(sources)


def _render_rule_expert_suggestions() -> None:
    with st.container(key="starter-chips"):
        for row_start in range(0, len(RULE_EXPERT_SUGGESTIONS), 2):
            row = RULE_EXPERT_SUGGESTIONS[row_start : row_start + 2]
            cols = st.columns(len(row), gap="small")
            for offset, (column, suggestion) in enumerate(zip(cols, row, strict=True), row_start):
                with column:
                    if st.button(
                        suggestion,
                        key=f"rule-expert-suggestion-{offset}",
                        width="stretch" if len(row) > 1 else "content",
                    ):
                        st.session_state[CHAT_PENDING_KEY] = suggestion
                        st.session_state[CHAT_PENDING_TS_KEY] = _now_label()
                        st.session_state.pop(CHAT_RETRY_KEY, None)
                        st.rerun()


def _render_rule_expert(agentos: AgentOSSettings) -> None:
    session_id = _chat_session_id()
    messages = _chat_messages()

    raw_pending = st.session_state.get(CHAT_PENDING_KEY)
    pending = raw_pending.strip() if isinstance(raw_pending, str) else None
    pending = pending or None
    retrying = bool(st.session_state.get(CHAT_RETRY_KEY))
    if pending is not None and not retrying:
        messages.append(
            {
                "role": "user",
                "content": pending,
                "timestamp": str(st.session_state.get(CHAT_PENDING_TS_KEY) or _now_label()),
            }
        )
    if pending is None:
        st.session_state.pop(CHAT_PENDING_KEY, None)
        st.session_state.pop(CHAT_PENDING_TS_KEY, None)
        st.session_state.pop(CHAT_RETRY_KEY, None)

    with st.container(key="chat-shell"):
        with st.container(key="chat-toolbar", horizontal=True, horizontal_alignment="right"):
            st.button(
                "New chat",
                key="new-chat",
                on_click=_start_new_chat,
                width="content",
            )
        with st.container(key="chat-transcript"):
            if not messages and pending is None:
                st.html(components.chat_empty_html())
                _render_rule_expert_suggestions()
            else:
                for index, message in enumerate(messages):
                    if isinstance(message, dict):
                        _render_chat_message(index, message)
                if pending is not None:
                    with st.container(key=f"chat-assistant-{len(messages)}"):
                        st.html(components.chat_role_label_html("assistant"))
                        st.html(components.chat_status_html())
            scroll_token = f"{len(messages)}-{int(pending is not None)}-{int(retrying)}"
            st.html(
                components.chat_scroll_html(scroll_token),
                unsafe_allow_javascript=True,
            )
        with st.container(key="chat-composer"):
            prompt = st.chat_input(
                "Ask about an NFL rule…",
                key="chat-input",
                disabled=pending is not None,
            )

        if pending is not None:
            try:
                reply = runtime.request_rule_expert(pending, session_id, agentos)
            except (runtime.AgentOSError, OpenAIError, ValueError, RuntimeError, OSError) as exc:
                logger.exception("Rule expert request failed")
                title, message = _chat_error(exc)
                _mark_last_user_error(title, message)
                st.session_state.pop(CHAT_PENDING_KEY, None)
                st.session_state.pop(CHAT_PENDING_TS_KEY, None)
                st.session_state.pop(CHAT_RETRY_KEY, None)
                st.rerun()
            else:
                messages.append({"role": "assistant", "content": reply, "timestamp": _now_label()})
                st.session_state.pop(CHAT_PENDING_KEY, None)
                st.session_state.pop(CHAT_PENDING_TS_KEY, None)
                st.session_state.pop(CHAT_RETRY_KEY, None)
                st.rerun()

    if prompt and prompt.strip():
        st.session_state[CHAT_PENDING_KEY] = prompt.strip()
        st.session_state[CHAT_PENDING_TS_KEY] = _now_label()
        st.session_state.pop(CHAT_RETRY_KEY, None)
        st.rerun()


def _render_clip_step(retrieval: RetrievalSettings, max_window_seconds: float) -> None:
    st.html(
        components.step_header_html(
            "Clip",
            f"Upload a clip and crop the action window (max {max_window_seconds:g}s).",
        )
    )
    current = st.session_state.get(CLIP_PATH_KEY)
    current_clip = current if isinstance(current, Path) and current.is_file() else None
    uploaded: _UploadedClip | None = None
    if current_clip is None:
        with st.container(key="clip-upload"):
            uploaded = st.file_uploader(
                "Upload one clip",
                type=list(VIDEO_TYPES),
                accept_multiple_files=False,
                key=UPLOAD_KEY,
                label_visibility="collapsed",
            )

    clip_key: str | None = None
    clip_name = ""
    clip_suffix = ""
    clip_size = 0
    preview_data: str | bytes | None = None
    preview_format = "video/mp4"
    if current_clip is not None:
        clip_key = f"path:{current_clip}"
        clip_name = current_clip.name
        clip_suffix = current_clip.suffix
        clip_size = current_clip.stat().st_size
        preview_data = str(current_clip)
        preview_format = runtime.video_mime_type(current_clip)
    elif uploaded is not None:
        data = uploaded.getvalue()
        clip_key = f"upload:{uploaded.name}:{len(data)}"
        clip_name = uploaded.name
        clip_suffix = Path(uploaded.name).suffix
        clip_size = len(data)
        preview_data = data
        preview_format = uploaded.type or "video/mp4"

    can_continue = False
    start_seconds = 0.0
    end_seconds = 0.0
    duration: float | None = None
    if clip_key is not None and preview_data is not None:
        duration = _clip_duration(
            clip_key,
            current_clip,
            uploaded if current_clip is None else None,
        )
        if duration is not None:
            preview_start, preview_end = _init_window_state(
                clip_key,
                duration,
                max_window_seconds,
            )
            video_start, video_end = _video_window(preview_start, preview_end)
            with st.container(key="clip-preview", border=True):
                st.video(
                    preview_data,
                    format=preview_format,
                    start_time=video_start,
                    end_time=video_end,
                    alt=f"Preview of {clip_name}",
                )
                st.html(components.clip_meta_html(clip_name, clip_suffix, clip_size))
            fits_window = duration <= max_window_seconds + 1e-6
            if fits_window:
                start_seconds, end_seconds = 0.0, duration
                window_valid = True
                st.html(components.window_summary_html(0.0, duration, duration))
                st.caption(
                    f"Clip is within the {max_window_seconds:g}s limit, "
                    "so the whole clip is reviewed."
                )
            else:
                start_seconds, end_seconds, window_valid = _render_action_window(
                    clip_key,
                    duration,
                    max_window_seconds,
                )
                with st.container(
                    key="window-actions",
                    horizontal=True,
                    wrap=True,
                    gap="small",
                    vertical_alignment="center",
                ):
                    st.button(
                        f"First {max_window_seconds:g}s",
                        key="window-first-15",
                        on_click=_set_window,
                        args=(clip_key, 0.0, min(duration, max_window_seconds)),
                    )
                    st.button(
                        "Reset",
                        key="window-reset",
                        on_click=_set_window,
                        args=(clip_key, 0.0, min(duration, max_window_seconds)),
                    )
            can_continue = window_valid

    if st.button(
        "Continue",
        key="clip-continue",
        type="primary",
        disabled=not can_continue,
        width="stretch",
    ):
        if current_clip is None and uploaded is not None and duration is not None:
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
                st.html(components.error_html(str(exc), title="Could not save clip"))
                return
            st.session_state[CLIP_PATH_KEY] = clip_path
            st.session_state[_clip_window_key(f"path:{clip_path}")] = (
                start_seconds,
                end_seconds,
            )
        elif current_clip is not None:
            clip_path = current_clip
            st.session_state[CLIP_PATH_KEY] = clip_path
        else:
            return
        st.session_state[WIZARD_WINDOW_KEY] = (start_seconds, end_seconds)
        st.session_state[WIZARD_DURATION_KEY] = duration
        st.session_state[WIZARD_STEP_KEY] = STEP_QUESTION
        st.session_state.pop(ERROR_KEY, None)
        st.session_state[SCROLL_TOP_KEY] = True
        st.rerun()


def _render_question_pickers() -> str:
    selected_presets: list[str] = []
    stored = st.session_state.get(QUESTION_KEY)
    stored_question = stored.strip() if isinstance(stored, str) else ""
    for group, questions in PRESET_QUESTION_GROUPS.items():
        visible_questions = questions
        hidden_questions: tuple[str, ...] = ()
        if group == "Penalty" and len(questions) > PENALTY_VISIBLE_COUNT:
            visible_questions = questions[:PENALTY_VISIBLE_COUNT]
            hidden_questions = questions[PENALTY_VISIBLE_COUNT:]
        widget_key = _preset_widget_key(group)
        if widget_key not in st.session_state:
            st.session_state[widget_key] = (
                stored_question if stored_question in visible_questions else None
            )
        value = st.pills(
            group,
            visible_questions,
            key=widget_key,
            on_change=_on_preset_change,
            args=(widget_key,),
            wrap=True,
        )
        if isinstance(value, str) and value:
            selected_presets.append(value)
        if hidden_questions:
            expanded = bool(st.session_state.get(PENALTY_EXPANDED_KEY)) or (
                stored_question in hidden_questions
            )
            if expanded:
                st.session_state[PENALTY_EXPANDED_KEY] = True
                if PENALTY_MORE_WIDGET_KEY not in st.session_state:
                    st.session_state[PENALTY_MORE_WIDGET_KEY] = (
                        stored_question if stored_question in hidden_questions else None
                    )
                more_value = st.pills(
                    group,
                    hidden_questions,
                    key=PENALTY_MORE_WIDGET_KEY,
                    on_change=_on_preset_change,
                    args=(PENALTY_MORE_WIDGET_KEY,),
                    label_visibility="collapsed",
                    wrap=True,
                )
                if isinstance(more_value, str) and more_value:
                    selected_presets.append(more_value)
            else:
                more_count = len(hidden_questions)
                if st.button(
                    f"+ {more_count} more",
                    key="penalty-more-toggle",
                ):
                    st.session_state[PENALTY_EXPANDED_KEY] = True
                    st.rerun()
    if selected_presets:
        question = selected_presets[-1]
    else:
        question = stored_question if stored_question in PRESET_QUESTIONS else DEFAULT_QUESTION
    st.session_state[QUESTION_KEY] = question
    return question


def _submit_review(
    question: str,
    clip_path: Path,
    window: tuple[float, float, float],
) -> None:
    start, end, duration = window
    end_seconds = None if end >= duration - 1e-6 else end
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[WIZARD_WINDOW_KEY] = (start, end)
    st.session_state[WIZARD_DURATION_KEY] = duration
    st.session_state[CLIP_PATH_KEY] = clip_path
    st.session_state[PENDING_KEY] = runtime.PendingReview(
        question=question,
        clip_path=clip_path,
        start_seconds=start,
        end_seconds=end_seconds,
    )
    st.session_state[WIZARD_STEP_KEY] = STEP_REVIEW
    st.session_state[SCROLL_TOP_KEY] = True
    st.rerun()


def _render_question_step() -> None:
    error = st.session_state.get(ERROR_KEY)
    if isinstance(error, tuple) and len(error) == 2:
        st.html(components.error_html(str(error[1]), title=str(error[0])))
    st.html(
        components.step_header_html(
            "Question",
            "Pick a question about the clip.",
        )
    )
    current = st.session_state.get(CLIP_PATH_KEY)
    current_clip = current if isinstance(current, Path) and current.is_file() else None
    with st.container(key="question-card", border=True):
        question = _render_question_pickers()
    window = _wizard_window(current_clip) if current_clip is not None else None
    if current_clip is not None and window is not None:
        start, end, duration = window
        st.html(
            components.review_summary_html(
                clip_name=current_clip.name,
                suffix=current_clip.suffix,
                size_bytes=current_clip.stat().st_size,
                window=components.window_label(start, end, duration),
                question=question,
            )
        )
    else:
        st.html(
            components.error_html(
                "Clip or action window missing. Go back and choose a clip.",
                title="Clip missing",
            )
        )
    with st.container(key="question-actions"):
        back_col, review_col = st.columns([1, 2], gap="small")
        with back_col:
            st.button(
                "Back",
                key="question-back",
                on_click=_back_to_clip,
                width="stretch",
            )
        with review_col:
            clicked = st.button(
                "Review clip",
                key="review-button",
                type="primary",
                disabled=current_clip is None or not question or window is None,
                width="stretch",
            )
            if clicked and current_clip is not None and window is not None:
                _submit_review(question, current_clip, window)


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
        _restore_question_inputs(pending.question)
        st.session_state[ERROR_KEY] = error or (
            "Review failed",
            "The review service returned no result. Try again in a moment.",
        )
        st.session_state[WIZARD_STEP_KEY] = STEP_QUESTION
        st.session_state[SCROLL_TOP_KEY] = True
        st.rerun()
        return

    st.session_state[RESULT_KEY] = outcome
    st.session_state[CLIP_PATH_KEY] = pending.clip_path
    st.session_state.pop(ERROR_KEY, None)
    st.session_state[WIZARD_STEP_KEY] = STEP_RESULT
    st.session_state[SCROLL_TOP_KEY] = True
    st.rerun()


def _render_reviewing(pending: runtime.PendingReview, agentos: AgentOSSettings) -> None:
    window = _wizard_window(pending.clip_path)
    window_text = ""
    if window is not None:
        start, end, duration = window
        window_text = components.window_label(start, end, duration)
    st.html(
        components.loading_html(
            clip_name=pending.clip_path.name,
            question=pending.question,
            window=window_text,
        ),
        unsafe_allow_javascript=True,
    )
    with st.container(key="app-footer"):
        st.html(components.footer_html(__version__))
    _run_pending_review(pending, agentos)


def _render_results(outcome: runtime.ReviewOutcome) -> None:
    start, end, duration = _outcome_window(outcome)
    window_text = components.window_label(start, end, duration)
    st.html(
        components.verdict_html(
            outcome.verdict.verdict,
            outcome.question,
            clip_name=outcome.clip_path.name,
            window=window_text,
        )
    )
    st.html(components.section_header_html("Reasoning", "NFL Rulebook pages cited"))
    st.html(components.rule_panel_html(outcome.verdict.reason))
    frame_count = len(outcome.frames)
    frame_label = "frame" if frame_count == 1 else "frames"
    st.html(components.section_header_html("Evidence", f"{frame_count} sampled {frame_label}"))
    video_start, video_end = _video_window(start, end)
    with st.container(key="result-preview", border=True):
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
    with st.container(key="result-actions", horizontal=True, wrap=True, gap="small"):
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
            key="download-report",
            type="primary",
        )
        st.button("Edit question", key="edit-question", on_click=_edit_question)
        st.button("New review", key="new-review", on_click=_start_new_review)


def _render_clip_flow(
    retrieval: RetrievalSettings,
    agentos: AgentOSSettings,
    max_window_seconds: float,
) -> None:
    pending = st.session_state.get(PENDING_KEY)
    valid_pending = pending if isinstance(pending, runtime.PendingReview) else None
    outcome = st.session_state.get(RESULT_KEY)
    step = st.session_state.get(WIZARD_STEP_KEY, STEP_CLIP)
    if not isinstance(step, int) or step not in (
        STEP_CLIP,
        STEP_QUESTION,
        STEP_REVIEW,
        STEP_RESULT,
    ):
        step = STEP_CLIP
    if valid_pending is not None:
        step = STEP_REVIEW
    active_step = min(step, 3)
    st.html(components.stepper_html(active_step, complete=step == STEP_RESULT))

    if valid_pending is not None:
        _render_reviewing(valid_pending, agentos)
    elif isinstance(outcome, runtime.ReviewOutcome) and step == STEP_RESULT:
        _render_results(outcome)
    elif step in (STEP_QUESTION, STEP_REVIEW):
        _render_question_step()
    else:
        _render_clip_step(retrieval, max_window_seconds)


def main() -> None:
    """Render the rule-proof Streamlit app."""
    st.set_page_config(
        page_title="rule-proof | NFL Rulebook Review",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html(_CSS_PATH)
    _init_state()
    settings = runtime.get_settings()
    scroll_top = bool(st.session_state.pop(SCROLL_TOP_KEY, False))
    view = st.session_state.get(VIEW_KEY, VIEW_LANDING)
    if view not in (VIEW_LANDING, VIEW_CLIP, VIEW_RULE_EXPERT):
        view = VIEW_LANDING
    pending_review = st.session_state.get(PENDING_KEY)
    showing_loading = view == VIEW_CLIP and isinstance(pending_review, runtime.PendingReview)
    with st.container(key="page"):
        _render_app_bar(view)
        if view == VIEW_CLIP:
            with st.container(key="clip-flow"):
                _render_clip_flow(
                    settings.retrieval,
                    settings.agentos,
                    settings.video.max_window_seconds,
                )
        elif view == VIEW_RULE_EXPERT:
            _render_rule_expert(settings.agentos)
        else:
            _render_landing()
        if scroll_top:
            st.html(components.scroll_to_top_html(), unsafe_allow_javascript=True)
        if not showing_loading:
            with st.container(key="app-footer"):
                st.html(components.footer_html(__version__))


main()
