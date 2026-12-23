import base64
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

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


def resolve_device(device: str) -> str:
    """Resolve an inference device setting.

    Args:
        device: Explicit device string or ``"auto"``.

    Returns:
        Device string suitable for Ultralytics.
    """
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _iter_video_frames(
    source: Path,
    *,
    target_fps: float,
    max_seconds: float,
) -> Iterator[tuple[int, float, np.ndarray]]:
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


def _frame_state(
    result: object,
    frame_shape: tuple[int, int],
) -> list[tuple[int | None, float, float]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    centers = boxes.xywh[:, :2].detach().cpu().numpy()
    ids = boxes.id
    track_ids: list[int | None] = (
        [int(value) for value in ids.int().cpu().tolist()]
        if ids is not None
        else [None] * len(centers)
    )
    height, width = frame_shape
    return [
        (track_id, float(x) / width, float(y) / height)
        for track_id, (x, y) in zip(track_ids, centers, strict=True)
    ]


def _score_state(
    previous: list[tuple[int | None, float, float]],
    current: list[tuple[int | None, float, float]],
) -> float:
    if not previous:
        return 0.0
    if not current:
        return 1.0

    previous_map = {track_id: (x, y) for track_id, x, y in previous if track_id is not None}
    current_map = {track_id: (x, y) for track_id, x, y in current if track_id is not None}
    common = sorted(previous_map.keys() & current_map.keys())
    motion = 0.0
    if common:
        deltas = np.array(
            [
                (
                    current_map[track_id][0] - previous_map[track_id][0],
                    current_map[track_id][1] - previous_map[track_id][1],
                )
                for track_id in common
            ],
            dtype=np.float32,
        )
        if len(deltas) >= 3:
            deltas = deltas - np.median(deltas, axis=0)
        motion = float(np.max(np.linalg.norm(deltas, axis=1)))

    pair_change = 0.0
    if len(common) >= 2:
        for first_index, first_id in enumerate(common):
            for second_id in common[first_index + 1 :]:
                old_distance = np.linalg.norm(
                    np.array(previous_map[first_id]) - np.array(previous_map[second_id])
                )
                new_distance = np.linalg.norm(
                    np.array(current_map[first_id]) - np.array(current_map[second_id])
                )
                pair_change = max(pair_change, abs(float(old_distance - new_distance)))

    count_change = abs(len(current) - len(previous)) / max(len(current), len(previous), 1)
    return motion + pair_change + 0.25 * count_change


def _select_indices(
    rows: list[tuple[int, float, float]],
    settings: VideoSettings,
) -> list[int]:
    if not rows:
        return []
    times = [time for _, time, _ in rows]
    selected: set[int] = {rows[0][0], rows[-1][0]}
    selected_times = {time for index, time, _ in rows if index in selected}
    duration = times[-1] - times[0]
    coverage = max(
        settings.major_coverage_seconds,
        duration / max(settings.max_major_frames * 0.5, 1.0),
    )
    next_coverage = 0.0
    for index, time, _ in rows:
        if time >= next_coverage and len(selected) < settings.max_major_frames:
            selected.add(index)
            selected_times.add(time)
            next_coverage = time + coverage

    ranked = sorted(rows, key=lambda row: row[2], reverse=True)
    while len(selected) < settings.max_major_frames:
        candidates = [
            (index, time)
            for index, time, _ in ranked
            if index not in selected
            and all(abs(time - kept_time) >= settings.min_major_gap for kept_time in selected_times)
        ]
        if not candidates:
            break
        index, time = candidates[0]
        selected.add(index)
        selected_times.add(time)
    return sorted(selected)


def select_major_frames(
    source: Path,
    output_dir: Path,
    settings: VideoSettings,
) -> list[SelectedFrame]:
    """Select and save representative frames across a clip using YOLO tracking.

    Args:
        source: Input video clip.
        output_dir: Directory for selected full-resolution JPEG frames.
        settings: Video preprocessing and model settings.

    Returns:
        Saved frames with timestamps in chronological order.

    Raises:
        FileNotFoundError: If the source clip does not exist.
        VideoProcessingError: If the video cannot be opened or has invalid FPS.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    model = YOLO(settings.model)
    device = resolve_device(settings.device)
    rows: list[tuple[int, float, float]] = []
    previous_state: list[tuple[int | None, float, float]] = []
    previous_gray: np.ndarray | None = None

    for index, timestamp, image in _iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        result = model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            conf=settings.confidence,
            device=device,
            verbose=False,
        )[0]
        state = _frame_state(result, image.shape[:2])
        gray = cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_BGR2GRAY)
        visual_change = (
            0.0
            if previous_gray is None
            else float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0
        )
        score = 2.0 * visual_change + _score_state(previous_state, state)
        rows.append((index, timestamp, score))
        previous_state = state
        previous_gray = gray

    selected = _select_indices(rows, settings)
    selected_set = set(selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[SelectedFrame] = []
    row_times = {index: timestamp for index, timestamp, _ in rows}
    for index, _, image in _iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if index not in selected_set:
            continue
        timestamp = row_times[index]
        path = output_dir / f"frame_{index:06d}_{timestamp:05.2f}s.jpg"
        cv2.imwrite(str(path), image)
        saved.append(SelectedFrame(index=index, timestamp=timestamp, path=path))
    return saved


def image_data_url(path: Path) -> str:
    """Encode a local image as a base64 data URL for chat completions.

    Args:
        path: Local image path.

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
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
