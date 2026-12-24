import base64
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scenedetect import AdaptiveDetector, VideoOpenFailure, detect
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC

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


@dataclass(frozen=True, slots=True)
class _TrackState:
    track_id: int | None
    x: float
    y: float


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


def _detect_scene_cuts(source: Path) -> set[int]:
    try:
        scenes = detect(str(source), AdaptiveDetector(), start_in_scene=True)
    except VideoOpenFailure as exc:
        raise VideoProcessingError(f"Could not open video: {source}") from exc
    return {start.frame_num for start, _ in scenes if start.frame_num > 0}


def _reset_tracker(model: YOLO) -> None:
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) if predictor is not None else None
    if trackers:
        for tracker in trackers:
            tracker.reset()


def _frame_state(
    result: object,
    frame_shape: tuple[int, int],
) -> list[_TrackState]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xywh = boxes.xywh.detach().cpu().numpy()
    ids = boxes.id
    track_ids: list[int | None] = (
        [int(value) for value in ids.int().cpu().tolist()]
        if ids is not None
        else [None] * len(xywh)
    )
    height, width = frame_shape
    return [
        _TrackState(
            track_id=track_id,
            x=float(x) / width,
            y=float(y) / height,
        )
        for track_id, (x, y, _, _) in zip(track_ids, xywh, strict=True)
    ]


def _motion_score(
    previous: list[_TrackState],
    current: list[_TrackState],
    warp: np.ndarray,
    frame_shape: tuple[int, int],
) -> float:
    if not previous:
        return 0.0
    height, width = frame_shape
    diagonal = float(np.hypot(width, height))
    previous_by_id = {track.track_id: track for track in previous if track.track_id is not None}
    total = 0.0
    for track in current:
        if track.track_id is None or track.track_id not in previous_by_id:
            continue
        old = previous_by_id[track.track_id]
        warped = warp @ np.array([old.x * width, old.y * height, 1.0], dtype=np.float64)
        dx = track.x * width - warped[0]
        dy = track.y * height - warped[1]
        total += float(np.hypot(dx, dy) / diagonal)
    return total


def _smooth_scores(
    scores: np.ndarray,
    times: np.ndarray,
    smoothing_seconds: float,
) -> np.ndarray:
    if smoothing_seconds <= 0 or len(scores) < 2:
        return scores
    deltas = np.diff(times)
    positive = deltas[deltas > 0]
    if positive.size == 0:
        return scores
    interval = float(np.median(positive))
    window = max(1, round(smoothing_seconds / interval))
    if window <= 1:
        return scores
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(scores, kernel, mode="same")


def _select_indices(
    rows: list[tuple[int, float, float]],
    settings: VideoSettings,
) -> list[int]:
    if not rows:
        return []
    budget = min(settings.max_major_frames, len(rows))
    times = np.array([time for _, time, _ in rows], dtype=np.float64)
    scores = np.array([score for _, _, score in rows], dtype=np.float64)
    smoothed = _smooth_scores(scores, times, settings.motion_smoothing_seconds)

    selected: set[int] = set()
    selected_times: list[float] = []

    def can_add(row_index: int) -> bool:
        time = float(times[row_index])
        return all(abs(time - kept) >= settings.min_major_gap for kept in selected_times)

    coverage_count = min(budget, max(2, round(budget * settings.major_coverage_ratio)))
    action_count = budget - coverage_count
    if action_count > 0 and float(np.ptp(smoothed)) > 0:
        ranked = sorted(range(len(rows)), key=lambda i: (-smoothed[i], times[i]))
        for row_index in ranked:
            if len(selected) >= action_count:
                break
            if can_add(row_index):
                selected.add(row_index)
                selected_times.append(float(times[row_index]))

    remaining = budget - len(selected)
    if remaining > 0:
        targets = (
            np.linspace(times[0], times[-1], remaining)
            if remaining > 1
            else np.array([(times[0] + times[-1]) / 2])
        )
        for target in targets:
            candidates = [i for i in range(len(rows)) if i not in selected and can_add(i)]
            if not candidates:
                continue
            row_index = min(candidates, key=lambda i: (abs(times[i] - target), times[i]))
            selected.add(row_index)
            selected_times.append(float(times[row_index]))
            if len(selected) >= budget:
                break
    return sorted(rows[row_index][0] for row_index in selected)


def select_major_frames(
    source: Path,
    output_dir: Path,
    settings: VideoSettings,
) -> list[SelectedFrame]:
    """Select and save representative frames across a clip.

    Shots are detected with PySceneDetect, camera motion is estimated with
    Ultralytics GMC, and tracked objects are scored with the BoT-SORT tracker.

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
    cut_frames = _detect_scene_cuts(source)
    model = YOLO(settings.model)
    device = resolve_device(settings.device)
    gmc = GMC(method="orb", downscale=2)
    rows: list[tuple[int, float, float]] = []
    previous_tracks: list[_TrackState] = []
    previous_index: int | None = None

    for index, timestamp, image in _iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if previous_index is not None and any(previous_index < cut <= index for cut in cut_frames):
            gmc.reset_params()
            _reset_tracker(model)
            previous_tracks = []
        warp = gmc.apply(image)
        result = model.track(
            image,
            persist=True,
            tracker=settings.tracker,
            conf=settings.confidence,
            device=device,
            verbose=False,
        )[0]
        tracks = _frame_state(result, image.shape[:2])
        score = _motion_score(previous_tracks, tracks, warp, image.shape[:2])
        rows.append((index, timestamp, score))
        previous_tracks = tracks
        previous_index = index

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
