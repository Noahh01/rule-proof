import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st
from pydantic import ValidationError

from rule_proof.agents.models import ClipEvidenceFrame, ClipReviewResult, ClipVerdict
from rule_proof.settings import AgentOSSettings, RetrievalSettings, Settings
from rule_proof.ui.presets import VIDEO_EXTENSIONS, VIDEO_MIME_TYPES

ProgressCallback = Callable[[str], None]

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


class AgentOSError(RuntimeError):
    """Raised when the AgentOS workflow API cannot complete a review."""


@dataclass(frozen=True, slots=True)
class ReviewOutcome:
    """Finished clip review plus the evidence the UI needs to display it."""

    verdict: ClipVerdict
    question: str
    clip_path: Path
    frames: tuple[ClipEvidenceFrame, ...]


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


def _notify(on_progress: ProgressCallback | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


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


def request_review(
    question: str,
    clip_path: Path,
    agentos: AgentOSSettings,
) -> ClipReviewResult:
    """Run the clip-review workflow through the AgentOS HTTP API.

    Args:
        question: Question about the clip.
        clip_path: Local path to the clip to analyze.
        agentos: AgentOS endpoint and timeout settings.

    Returns:
        Review result returned by the AgentOS workflow.

    Raises:
        AgentOSError: If the request fails or AgentOS returns an invalid result.
    """
    payload = {
        "question": question,
        "clip_path": str(clip_path.resolve()),
    }
    url = f"{agentos.base_url.rstrip('/')}/workflows/clip-review/runs"
    try:
        response = httpx.post(
            url,
            data={"message": json.dumps(payload), "stream": "false"},
            timeout=agentos.timeout_seconds,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise AgentOSError(
            f"AgentOS returned {exc.response.status_code}: {_error_detail(exc.response)}"
        ) from exc
    except httpx.HTTPError as exc:
        raise AgentOSError(f"Could not reach AgentOS at {agentos.base_url}: {exc}") from exc

    try:
        body = response.json()
    except ValueError as exc:
        raise AgentOSError("AgentOS returned an invalid JSON response.") from exc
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
    on_progress: ProgressCallback | None = None,
) -> ReviewOutcome:
    """Run the AgentOS workflow and package its returned evidence for the UI.

    Args:
        question: User question about the clip.
        clip_path: Clip to analyze.
        agentos: AgentOS endpoint and timeout settings.
        on_progress: Optional callback receiving human-readable progress messages.

    Returns:
        Review outcome with verdict and sampled evidence frames.
    """
    _notify(on_progress, "Sending the clip to the AgentOS workflow...")
    result = request_review(question, clip_path, agentos)
    _notify(on_progress, "Preparing the evidence gallery...")
    return ReviewOutcome(
        verdict=result.verdict,
        question=question,
        clip_path=clip_path,
        frames=tuple(result.frames),
    )
