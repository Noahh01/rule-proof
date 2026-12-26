import base64
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rule_proof.settings import VideoSettings

_IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be processed."""


@dataclass(frozen=True, slots=True)
class SelectedFrame:
    """A selected clip frame with its original timestamp.

    Attributes:
        index: Original video frame index.
        timestamp: Time in seconds from clip start.
        path: Saved image path.
    """

    index: int
    timestamp: float
    path: Path


def iter_video_frames(
    source: Path,
    *,
    target_fps: float,
    max_seconds: float,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield source frames sampled at the target FPS up to the duration cap.

    Args:
        source: Input video clip.
        target_fps: Target sampling FPS.
        max_seconds: Maximum clip duration to process.

    Yields:
        Tuples of frame index, timestamp in seconds, and frame image.

    Raises:
        VideoProcessingError: If the video cannot be opened or has invalid FPS.
    """
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise VideoProcessingError(f"Could not open video: {source}")
    native_fps = capture.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        capture.release()
        raise VideoProcessingError("Video has invalid FPS")

    step = max(1, round(native_fps / target_fps))
    max_frames = int(max_seconds * native_fps)
    index = 0
    try:
        while index < max_frames:
            ok, image = capture.read()
            if not ok:
                break
            if index % step == 0:
                yield index, index / native_fps, image
            index += 1
    finally:
        capture.release()


def select_major_frames(
    source: Path,
    output_dir: Path,
    settings: VideoSettings,
) -> list[SelectedFrame]:
    """Select and save frames evenly across the full clip.

    Args:
        source: Input video clip.
        output_dir: Directory for selected full-resolution JPEG frames.
        settings: Video preprocessing settings.

    Returns:
        Saved frames with timestamps in chronological order.

    Raises:
        FileNotFoundError: If the source clip does not exist.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    output_dir.mkdir(parents=True, exist_ok=True)
    step = 1.0 / settings.selection_fps
    saved: list[SelectedFrame] = []
    last_time: float | None = None
    for index, timestamp, image in iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if last_time is not None and timestamp - last_time < step - 1e-9:
            continue
        path = output_dir / f"frame_{index:06d}_{timestamp:05.2f}s.jpg"
        cv2.imwrite(str(path), image)
        saved.append(SelectedFrame(index=index, timestamp=timestamp, path=path))
        last_time = timestamp
    return saved


def image_data_url(path: Path, *, max_width: int | None = None) -> str:
    """Encode a local image as a base64 data URL for chat completions.

    Args:
        path: Local image path.
        max_width: Optional maximum width in pixels; larger images are downscaled
            to JPEG before encoding to reduce request payload size.

    Returns:
        Data URL containing the base64-encoded image.

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If the image format is unsupported.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    mime_type = _IMAGE_MIME_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError(f"Unsupported image format: {path.suffix or 'no extension'}")
    if max_width is not None:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        height, width = image.shape[:2]
        if width > max_width:
            scale = max_width / width
            image = cv2.resize(
                image,
                (max_width, max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError(f"Could not encode image: {path}")
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
