import logging
from datetime import datetime
from pathlib import Path
from typing import Protocol

import streamlit as st

from rule_proof.services.video_processor import VideoProcessingError
from rule_proof.ui import components, runtime
from rule_proof.ui.presets import DEFAULT_QUESTION, PRESET_QUESTION_GROUPS, PRESET_QUESTIONS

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
REVIEW_JOB_KEY = "review_job"
CHAT_JOB_KEY = "rule_expert_job"
_MIN_WINDOW_SECONDS = 5.0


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
    if view == VIEW_CLIP:
        _start_new_review()
        return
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
        REVIEW_JOB_KEY,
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


def _on_window_change(
    clip_key: str,
    duration: float,
    max_window_seconds: float,
    prev_start: float,
    prev_end: float,
) -> None:
    key = _clip_window_key(clip_key)
    value = st.session_state.get(key)
    if not (isinstance(value, tuple) and len(value) == 2):
        return
    start, end = float(value[0]), float(value[1])
    if start == prev_start and end == prev_end:
        return
    if start != prev_start:
        if end - start > max_window_seconds:
            start = end - max_window_seconds
        elif end - start < _MIN_WINDOW_SECONDS:
            start = end - _MIN_WINDOW_SECONDS
    elif end - start > max_window_seconds:
        end = start + max_window_seconds
    elif end - start < _MIN_WINDOW_SECONDS:
        end = start + _MIN_WINDOW_SECONDS
    start = min(max(start, 0.0), max(0.0, duration - _MIN_WINDOW_SECONDS))
    end = min(max(end, start + _MIN_WINDOW_SECONDS), duration)
    st.session_state[key] = (start, end)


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
    raw = st.session_state.get(key)
    if isinstance(raw, tuple) and len(raw) == 2:
        start, end = _clamp_window(float(raw[0]), float(raw[1]), duration)
    else:
        start, end = 0.0, min(duration, max_window_seconds)
    st.session_state[key] = (start, end)
    slider_start, slider_end = st.slider(
        "Action window",
        min_value=0.0,
        max_value=float(duration),
        step=0.1,
        format="%.1fs",
        key=key,
        on_change=_on_window_change,
        args=(clip_key, duration, max_window_seconds, start, end),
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


def _stored_window() -> tuple[float, float, float] | None:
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
    return None


def _remember_window(start: float, end: float, duration: float) -> tuple[float, float, float]:
    start, end = _clamp_window(start, end, duration)
    st.session_state[WIZARD_WINDOW_KEY] = (start, end)
    st.session_state[WIZARD_DURATION_KEY] = duration
    return start, end, duration


def _wizard_window(clip_path: Path) -> tuple[float, float, float] | None:
    stored = _stored_window()
    if stored is not None:
        return stored
    probed = _probe_duration(clip_path)
    if probed is None:
        return None
    raw = st.session_state.get(_clip_window_key(f"path:{clip_path}"))
    if isinstance(raw, tuple) and len(raw) == 2:
        start, end = float(raw[0]), float(raw[1])
    else:
        start, end = 0.0, probed
    return _remember_window(start, end, probed)


def _outcome_window(outcome: runtime.ReviewOutcome) -> tuple[float, float, float]:
    stored = _stored_window()
    if stored is not None:
        return stored
    duration = _probe_duration(outcome.clip_path)
    if duration is None:
        end = outcome.end_seconds if outcome.end_seconds is not None else outcome.start_seconds
        duration = max(float(end), outcome.start_seconds + 0.1)
    end = float(outcome.end_seconds) if outcome.end_seconds is not None else duration
    return _remember_window(outcome.start_seconds, end, duration)


def _review_error(exc: Exception) -> tuple[str, str]:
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
    if isinstance(exc, ValueError):
        return "Could not complete review", str(exc)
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
    return "Rule expert error", str(exc)


def _now_label() -> str:
    return datetime.now().strftime("%I:%M %p").lstrip("0")


def _clear_chat_pending() -> None:
    st.session_state.pop(CHAT_PENDING_KEY, None)
    st.session_state.pop(CHAT_PENDING_TS_KEY, None)
    st.session_state.pop(CHAT_RETRY_KEY, None)
    st.session_state.pop(CHAT_JOB_KEY, None)


def _start_new_chat() -> None:
    st.session_state[CHAT_MESSAGES_KEY] = []
    st.session_state[CHAT_SESSION_KEY] = runtime.new_chat_session_id()
    _clear_chat_pending()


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
