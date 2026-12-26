import base64
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import streamlit as st

from rule_proof.agents.models import ClipVerdict
from rule_proof.services.video_processor import (
    SelectedFrame,
    VideoProcessingError,
    select_major_frames,
)
from rule_proof.settings import Settings
from rule_proof.ui.presets import VIDEO_EXTENSIONS, VIDEO_MIME_TYPES
from rule_proof.workflows import ClipReviewService

ProgressCallback = Callable[[str], None]

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class FrameThumbnail:
    """Compact preview of a selected evidence frame."""

    timestamp: float
    data_url: str


@dataclass(frozen=True, slots=True)
class ReviewOutcome:
    """Finished clip review plus the evidence the UI needs to display it."""

    verdict: ClipVerdict
    question: str
    clip_path: Path
    frames: tuple[SelectedFrame, ...]
    thumbnails: tuple[FrameThumbnail, ...]


@st.cache_resource
def get_settings() -> Settings:
    """Load application settings once per server process.

    Returns:
        Application settings from the environment and `.env`.
    """
    return Settings()


@st.cache_resource
def get_review_service() -> ClipReviewService:
    """Build and cache the clip-review workflow service.

    Returns:
        Configured clip-review service.
    """
    return ClipReviewService(get_settings())


def new_review_id() -> str:
    """Return a short unique identifier for one review run.

    Returns:
        Hex review identifier.
    """
    return uuid4().hex[:12]


def _data_dir(settings: Settings) -> Path:
    return settings.retrieval.db_path.parent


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
    settings: Settings,
    review_id: str,
) -> Path:
    """Persist an uploaded clip under the local data directory.

    Args:
        filename: Original uploaded filename.
        data: Raw uploaded clip bytes.
        settings: Application settings with the retrieval database path.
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
    upload_dir = _data_dir(settings) / "uploads" / review_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / safe_name
    target.write_bytes(data)
    return target


def _frame_thumbnail(frame: SelectedFrame, *, max_width: int = 480) -> FrameThumbnail:
    image = cv2.imread(str(frame.path))
    if image is None:
        raise FileNotFoundError(f"Could not read selected frame: {frame.path}")
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        resized = (max_width, max(1, round(height * scale)))
        image = cv2.resize(image, resized, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError(f"Could not encode selected frame: {frame.path}")
    data_url = base64.b64encode(encoded.tobytes()).decode("ascii")
    return FrameThumbnail(timestamp=frame.timestamp, data_url=f"data:image/jpeg;base64,{data_url}")


def _notify(on_progress: ProgressCallback | None, message: str) -> None:
    if on_progress is not None:
        on_progress(message)


def run_review(
    question: str,
    clip_path: Path,
    *,
    settings: Settings,
    service: ClipReviewService,
    review_id: str,
    on_progress: ProgressCallback | None = None,
) -> ReviewOutcome:
    """Select evidence frames, review a clip, and build UI previews.

    Args:
        question: User question about the clip.
        clip_path: Clip to analyze.
        settings: Application settings for video preprocessing.
        service: Clip-review service used to run the workflow.
        review_id: Identifier for the current review run.
        on_progress: Optional callback receiving human-readable progress messages.

    Returns:
        Review outcome with verdict, frames, and thumbnails.

    Raises:
        VideoProcessingError: If no key frames can be selected.
        FileNotFoundError: If a selected frame cannot be read.
        ValueError: If a selected frame cannot be encoded.
    """
    frames_dir = _data_dir(settings) / "frames" / review_id
    _notify(on_progress, "Selecting key frames from the clip...")
    frames = select_major_frames(clip_path, frames_dir, settings.video)
    if not frames:
        raise VideoProcessingError("No key frames could be selected from this clip.")
    _notify(
        on_progress,
        f"Selected {len(frames)} key frames. Observing the clip and searching the NFL rulebook...",
    )
    verdict = service.review(question, frames)
    _notify(on_progress, "Building the evidence gallery...")
    thumbnails = tuple(_frame_thumbnail(frame) for frame in frames)
    return ReviewOutcome(
        verdict=verdict,
        question=question,
        clip_path=clip_path,
        frames=tuple(frames),
        thumbnails=thumbnails,
    )
