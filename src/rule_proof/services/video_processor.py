import base64
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rule_proof.settings import VideoSettings


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be processed."""


@dataclass(frozen=True, slots=True)
class SelectedFrame:
    """A selected clip frame with its original timestamp.

    Attributes:
        index: Original video frame index.
        timestamp: Time in seconds from clip start.
        jpeg: Encoded JPEG image bytes.
    """

    index: int
    timestamp: float
    jpeg: bytes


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


def _resize_to_max_width(image: np.ndarray, max_width: int | None) -> np.ndarray:
    """Downscale an image proportionally when wider than max_width."""
    if max_width is None:
        return image
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(
        image,
        (max_width, max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def encode_jpeg(
    image: np.ndarray,
    *,
    max_width: int | None = None,
    quality: int = 85,
) -> bytes:
    """Encode an image as JPEG bytes, optionally downscaling to max_width.

    Args:
        image: OpenCV image array.
        max_width: Optional maximum width in pixels.
        quality: JPEG quality factor from 0 to 100.

    Returns:
        Encoded JPEG bytes.

    Raises:
        ValueError: If OpenCV cannot encode the image.
    """
    resized = _resize_to_max_width(image, max_width)
    ok, buffer = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode image as JPEG")
    return buffer.tobytes()


def jpeg_data_url(jpeg: bytes, *, max_width: int | None = None) -> str:
    """Encode JPEG bytes as a base64 data URL, optionally downscaling to max_width.

    Args:
        jpeg: JPEG image bytes.
        max_width: Optional maximum width in pixels; wider images are downscaled
            and re-encoded as JPEG.

    Returns:
        Data URL containing the base64-encoded JPEG.

    Raises:
        ValueError: If JPEG bytes cannot be decoded for downscaling.
    """
    if max_width is not None:
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode JPEG bytes")
        if image.shape[1] > max_width:
            jpeg = encode_jpeg(image, max_width=max_width)
    encoded = base64.b64encode(jpeg).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def select_major_frames(
    source: Path,
    settings: VideoSettings,
) -> list[SelectedFrame]:
    """Select and encode frames evenly across the full clip.

    Args:
        source: Input video clip.
        settings: Video preprocessing settings.

    Returns:
        Selected frames with encoded JPEG bytes in chronological order.

    Raises:
        FileNotFoundError: If the source clip does not exist.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    step = 1.0 / settings.selection_fps
    selected: list[SelectedFrame] = []
    last_time: float | None = None
    for index, timestamp, image in iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if last_time is not None and timestamp - last_time < step - 1e-9:
            continue
        jpeg = encode_jpeg(image, max_width=settings.observer_image_max_width)
        selected.append(SelectedFrame(index=index, timestamp=timestamp, jpeg=jpeg))
        last_time = timestamp
    return selected
