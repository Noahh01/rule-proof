import json
import re
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st
from pydantic import ValidationError

from rule_proof.agents.models import ClipEvidenceFrame, ClipReviewResult, ClipVerdict
from rule_proof.services.video_processor import probe_video_duration
from rule_proof.settings import AgentOSSettings, RetrievalSettings, Settings
from rule_proof.ui.presets import VIDEO_EXTENSIONS, VIDEO_MIME_TYPES

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rule-proof")


class AgentOSError(RuntimeError):
    """Raised when the AgentOS workflow API cannot complete a review."""


@dataclass(frozen=True, slots=True)
class PendingReview:
    """Review request waiting to be rendered by the loading screen."""

    question: str
    clip_path: Path
    start_seconds: float = 0.0
    end_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ReviewOutcome:
    """Finished clip review plus the evidence the UI needs to display it."""

    verdict: ClipVerdict
    question: str
    clip_path: Path
    frames: tuple[ClipEvidenceFrame, ...]
    start_seconds: float = 0.0
    end_seconds: float | None = None


@st.cache_resource
def get_settings() -> Settings:
    """Load application settings once per server process.

    Returns:
        Application settings from the environment and `.env`.
    """
    return Settings()


def new_review_id() -> str:
    """Return a short unique identifier for one review run.

    Returns:
        Hex review identifier.
    """
    return uuid4().hex[:12]


def new_chat_session_id() -> str:
    """Return a unique identifier for one rule-expert chat thread.

    Returns:
        Chat session identifier.
    """
    return uuid4().hex


def _data_dir(retrieval: RetrievalSettings) -> Path:
    return retrieval.db_path.parent


def video_mime_type(path: Path) -> str:
    """Return the browser MIME type for a supported clip path.

    Args:
        path: Video clip path.

    Returns:
        MIME type string.

    Raises:
        ValueError: If the file extension is not a supported video type.
    """
    mime_type = VIDEO_MIME_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError(f"Unsupported video format: {path.suffix or 'unknown'}")
    return mime_type


def _safe_clip_filename(filename: str) -> str:
    base = Path(filename).name
    suffix = Path(base).suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video format: {suffix or 'unknown'}")
    stem = _UNSAFE_FILENAME.sub("_", Path(base).stem).strip("._-") or "clip"
    return f"{stem}{suffix}"


def save_uploaded_clip(
    filename: str,
    data: bytes,
    retrieval: RetrievalSettings,
    review_id: str,
) -> Path:
    """Persist an uploaded clip under the local data directory.

    Args:
        filename: Original uploaded filename.
        data: Raw uploaded clip bytes.
        retrieval: Retrieval settings with the local database path.
        review_id: Identifier for the current review run.

    Returns:
        Path to the saved clip.

    Raises:
        ValueError: If the filename or data is invalid.
        OSError: If the clip cannot be written.
    """
    if not data:
        raise ValueError("The uploaded clip is empty.")
    safe_name = _safe_clip_filename(filename)
    upload_dir = _data_dir(retrieval) / "uploads" / review_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / safe_name
    target.write_bytes(data)
    return target


def probe_clip_duration(path: Path) -> float:
    """Return the duration of a clip path in seconds.

    Args:
        path: Video clip path.

    Returns:
        Clip duration in seconds.
    """
    return probe_video_duration(path)


def probe_uploaded_duration(data: bytes, suffix: str) -> float:
    """Return the duration of uploaded clip bytes in seconds.

    Args:
        data: Raw uploaded clip bytes.
        suffix: Clip filename suffix, used by OpenCV to decode the format.

    Returns:
        Clip duration in seconds.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / f"clip{suffix}"
        path.write_bytes(data)
        return probe_video_duration(path)


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or response.reason_phrase
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail:
            return detail
    return response.text.strip() or response.reason_phrase


def _post_agentos(
    url: str,
    data: dict[str, str],
    agentos: AgentOSSettings,
) -> object:
    try:
        response = httpx.post(url, data=data, timeout=agentos.timeout_seconds)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise AgentOSError(
            f"AgentOS returned {exc.response.status_code}: {_error_detail(exc.response)}"
        ) from exc
    except httpx.HTTPError as exc:
        raise AgentOSError(f"Could not reach AgentOS at {agentos.base_url}: {exc}") from exc
    try:
        return response.json()
    except ValueError as exc:
        raise AgentOSError("AgentOS returned an invalid JSON response.") from exc


def request_review(
    question: str,
    clip_path: Path,
    agentos: AgentOSSettings,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> ClipReviewResult:
    """Run the clip-review workflow through the AgentOS HTTP API.

    Args:
        question: Question about the clip.
        clip_path: Local path to the clip to analyze.
        agentos: AgentOS endpoint and timeout settings.
        start_seconds: Start of the selected clip window in seconds.
        end_seconds: Optional end of the selected clip window in seconds.

    Returns:
        Review result returned by the AgentOS workflow.

    Raises:
        AgentOSError: If the request fails or AgentOS returns an invalid result.
    """
    payload: dict[str, object] = {
        "question": question,
        "clip_path": str(clip_path.resolve()),
    }
    if start_seconds > 0:
        payload["start_seconds"] = start_seconds
    if end_seconds is not None:
        payload["end_seconds"] = end_seconds
    url = f"{agentos.base_url}/workflows/clip-review/runs"
    body = _post_agentos(
        url,
        {"message": json.dumps(payload), "stream": "false"},
        agentos,
    )
    content = body.get("content") if isinstance(body, dict) else None
    if not isinstance(content, dict):
        raise AgentOSError("AgentOS returned no clip review.")
    try:
        return ClipReviewResult.model_validate(content)
    except ValidationError as exc:
        raise AgentOSError(f"AgentOS returned an invalid clip review: {exc}") from exc


def run_review(
    question: str,
    clip_path: Path,
    *,
    agentos: AgentOSSettings,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> ReviewOutcome:
    """Run the AgentOS workflow and package its returned evidence for the UI.

    Args:
        question: User question about the clip.
        clip_path: Clip to analyze.
        agentos: AgentOS endpoint and timeout settings.
        start_seconds: Start of the selected clip window in seconds.
        end_seconds: Optional end of the selected clip window in seconds.

    Returns:
        Review outcome with verdict and sampled evidence frames.
    """
    result = request_review(
        question,
        clip_path,
        agentos,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )
    return ReviewOutcome(
        verdict=result.verdict,
        question=question,
        clip_path=clip_path,
        frames=tuple(result.frames),
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )


def _agent_content(body: object) -> str | None:
    if not isinstance(body, dict):
        return None
    content = body.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


def submit_review(
    question: str,
    clip_path: Path,
    *,
    agentos: AgentOSSettings,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> Future[ReviewOutcome]:
    """Submit a clip review without blocking the Streamlit run."""
    return _EXECUTOR.submit(
        run_review,
        question,
        clip_path,
        agentos=agentos,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )


def submit_rule_expert(
    question: str,
    session_id: str,
    agentos: AgentOSSettings,
) -> Future[str]:
    """Submit a rule-expert question without blocking the Streamlit run."""
    return _EXECUTOR.submit(request_rule_expert, question, session_id, agentos)


def request_rule_expert(
    question: str,
    session_id: str,
    agentos: AgentOSSettings,
) -> str:
    """Ask the rule expert agent a rulebook question.

    Args:
        question: User's rulebook question.
        session_id: Chat thread identifier for in-session memory.
        agentos: AgentOS endpoint and timeout settings.

    Returns:
        Assistant response text.

    Raises:
        AgentOSError: If the request fails or AgentOS returns no answer.
    """
    url = f"{agentos.base_url}/agents/rule-expert/runs"
    body = _post_agentos(
        url,
        {
            "message": question,
            "session_id": session_id,
            "stream": "false",
        },
        agentos,
    )
    content = _agent_content(body)
    if content is None:
        raise AgentOSError("AgentOS returned no rule expert answer.")
    return content
