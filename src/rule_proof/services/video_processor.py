import base64
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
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


def probe_video_duration(source: Path) -> float:
    """Return the duration of a video clip in seconds.

    Args:
        source: Input video clip.

    Returns:
        Clip duration in seconds.

    Raises:
        FileNotFoundError: If the source clip does not exist.
        VideoProcessingError: If the video cannot be opened or has invalid metadata.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise VideoProcessingError(f"Could not open video: {source}")
    try:
        native_fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if native_fps <= 0 or frame_count <= 0:
        raise VideoProcessingError("Video has invalid FPS or frame count")
    return frame_count / native_fps


def validate_window(
    start_seconds: float,
    end_seconds: float | None,
    max_window_seconds: float,
) -> float:
    """Validate a clip window and return its duration in seconds.

    Args:
        start_seconds: Window start in seconds from the clip start.
        end_seconds: Optional window end in seconds.
        max_window_seconds: Maximum allowed window duration.

    Returns:
        Window duration in seconds.

    Raises:
        ValueError: If the window is invalid or exceeds the maximum.
    """
    if start_seconds < 0:
        raise ValueError("start_seconds must be non-negative")
    if end_seconds is not None and end_seconds <= start_seconds:
        raise ValueError("end_seconds must be greater than start_seconds")
    window_seconds = end_seconds - start_seconds if end_seconds is not None else max_window_seconds
    if window_seconds > max_window_seconds + 1e-9:
        raise ValueError(f"Window must not exceed {max_window_seconds:g} seconds")
    return window_seconds


def iter_video_frames(
    source: Path,
    *,
    target_fps: float,
    max_window_seconds: float,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield source frames sampled at the target FPS inside a clip window.

    Args:
        source: Input video clip.
        target_fps: Target sampling FPS.
        max_window_seconds: Maximum window duration to process.
        start_seconds: Window start in seconds from the clip start.
        end_seconds: Optional window end in seconds.

    Yields:
        Tuples of frame index, timestamp in seconds, and frame image.

    Raises:
        ValueError: If the requested window is invalid or exceeds the maximum.
        VideoProcessingError: If the video cannot be opened or has invalid FPS.
    """
    window_seconds = validate_window(start_seconds, end_seconds, max_window_seconds)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise VideoProcessingError(f"Could not open video: {source}")
    native_fps = capture.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        capture.release()
        raise VideoProcessingError("Video has invalid FPS")

    step = max(1, round(native_fps / target_fps))
    start_frame = int(round(start_seconds * native_fps))
    stop_frame = start_frame + int(round(window_seconds * native_fps))
    try:
        if start_frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        index = start_frame
        while index < stop_frame:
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


@lru_cache(maxsize=4)
def _select_major_frames_cached(
    source: str,
    mtime_ns: int,
    size: int,
    analysis_fps: float,
    selection_fps: float,
    observer_image_max_width: int,
    max_window_seconds: float,
    start_seconds: float,
    end_seconds: float | None,
) -> tuple[SelectedFrame, ...]:
    """Select frames for a clip window and cache the encoded result."""
    step = 1.0 / selection_fps
    selected: list[SelectedFrame] = []
    last_time: float | None = None
    for index, timestamp, image in iter_video_frames(
        Path(source),
        target_fps=analysis_fps,
        max_window_seconds=max_window_seconds,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    ):
        if last_time is not None and timestamp - last_time < step - 1e-9:
            continue
        jpeg = encode_jpeg(image, max_width=observer_image_max_width)
        selected.append(SelectedFrame(index=index, timestamp=timestamp, jpeg=jpeg))
        last_time = timestamp
    if not selected:
        raise ValueError("No frames selected in the requested clip window")
    return tuple(selected)


def select_major_frames(
    source: Path,
    settings: VideoSettings,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> list[SelectedFrame]:
    """Select and encode frames evenly across the requested clip window.

    Args:
        source: Input video clip.
        settings: Video preprocessing settings.
        start_seconds: Window start in seconds from the clip start.
        end_seconds: Optional window end in seconds.

    Returns:
        Selected frames with encoded JPEG bytes in chronological order.

    Raises:
        FileNotFoundError: If the source clip does not exist.
        ValueError: If the window is invalid or selects no frames.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    validate_window(start_seconds, end_seconds, settings.max_window_seconds)
    stat = source.stat()
    frames = _select_major_frames_cached(
        str(source.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        settings.analysis_fps,
        settings.selection_fps,
        settings.observer_image_max_width,
        settings.max_window_seconds,
        start_seconds,
        end_seconds,
    )
    return list(frames)
