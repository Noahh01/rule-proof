import base64
from collections import Counter
from collections.abc import Iterator, Sequence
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


_PERSON_CLASS = 0  # COCO class id for person.
_PEAK_PROMINENCE_FRACTION = 0.2
_PEAK_MIN_GAP_SECONDS = 0.5
_BURST_FRACTION = 0.7
_CAMERA_MIN_WINDOW_DENSITY = 0.5


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A sampled frame with estimated camera motion.

    Attributes:
        index: Original video frame index.
        timestamp: Time in seconds from clip start.
        warp: 2x3 affine camera warp from the previous frame to this frame.
        camera_motion: Frame-center displacement in pixels from the camera warp.
    """

    index: int
    timestamp: float
    warp: np.ndarray
    camera_motion: float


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
    height: float
    class_id: int = 0


@dataclass(frozen=True, slots=True)
class _FrameAnalysis:
    camera: CameraFrame
    width: int
    height: int
    shot: int
    tracks: tuple[_TrackState, ...]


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


def _camera_motion(warp: np.ndarray, frame_shape: tuple[int, ...]) -> float:
    """Measure frame-center pixel displacement from a camera warp."""
    height, width = frame_shape[:2]
    center = np.array([width / 2.0, height / 2.0, 1.0], dtype=np.float64)
    moved = warp @ center
    return float(np.hypot(moved[0] - center[0], moved[1] - center[1]))


def _detect_scene_cuts(source: Path) -> set[int]:
    try:
        scenes = detect(str(source), AdaptiveDetector(), start_in_scene=True)
    except VideoOpenFailure as exc:
        raise VideoProcessingError(f"Could not open video: {source}") from exc
    return {start.frame_num for start, _ in scenes if start.frame_num > 0}


def _iter_gmc_frames(
    source: Path,
    *,
    target_fps: float,
    max_seconds: float,
) -> Iterator[tuple[CameraFrame, np.ndarray, bool]]:
    cut_frames = _detect_scene_cuts(source)
    gmc = GMC(method="orb", downscale=2)
    previous_index: int | None = None
    for index, timestamp, image in iter_video_frames(
        source,
        target_fps=target_fps,
        max_seconds=max_seconds,
    ):
        is_cut = previous_index is not None and any(
            previous_index < cut <= index for cut in cut_frames
        )
        if is_cut:
            gmc.reset_params()
        warp = gmc.apply(image)
        yield (
            CameraFrame(
                index=index,
                timestamp=timestamp,
                warp=warp,
                camera_motion=_camera_motion(warp, image.shape),
            ),
            image,
            is_cut,
        )
        previous_index = index


def iter_camera_frames(
    source: Path,
    *,
    target_fps: float,
    max_seconds: float,
) -> Iterator[CameraFrame]:
    """Yield sampled frames with global camera motion estimated by GMC.

    Args:
        source: Input video clip.
        target_fps: Target sampling FPS.
        max_seconds: Maximum clip duration to process.

    Yields:
        Camera frame metadata with its camera warp and motion magnitude.
    """
    for frame, _, _ in _iter_gmc_frames(
        source,
        target_fps=target_fps,
        max_seconds=max_seconds,
    ):
        yield frame


def _active_runs(frames: Sequence[CameraFrame], motion_threshold: float) -> list[list[CameraFrame]]:
    runs: list[list[CameraFrame]] = []
    current: list[CameraFrame] = []
    for frame in frames:
        if frame.camera_motion >= motion_threshold:
            current.append(frame)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _camera_runs(
    frames: Sequence[CameraFrame],
    motion_threshold: float,
    min_run_seconds: float,
    min_active_density: float,
) -> list[list[CameraFrame]]:
    if len(frames) < 2:
        return []
    deltas = np.diff([frame.timestamp for frame in frames])
    deltas = deltas[deltas > 0]
    if deltas.size == 0:
        return []
    interval = float(np.median(deltas))
    merged: list[list[CameraFrame]] = []
    for run in _active_runs(frames, motion_threshold):
        if merged and run[0].timestamp - merged[-1][-1].timestamp <= min_run_seconds + 1e-9:
            merged[-1].extend(run)
        else:
            merged.append(list(run))
    kept: list[list[CameraFrame]] = []
    for run in merged:
        span = run[-1].timestamp - run[0].timestamp
        if span < min_run_seconds - 1e-9:
            continue
        expected = round(span / interval) + 1
        if len(run) / expected >= min_active_density:
            kept.append(run)
    return kept


def shortlist_camera_frames(
    frames: Sequence[CameraFrame],
    *,
    motion_threshold: float = 5.0,
    min_active_fraction: float = 0.15,
    min_run_seconds: float = 0.3,
    min_active_density: float = 0.5,
) -> list[CameraFrame]:
    """Shortlist sustained camera-motion runs above a pixel threshold.

    Brief motion spikes and sparse shake are filtered out: short gaps below
    ``min_run_seconds`` are bridged, then runs shorter than ``min_run_seconds``
    or less dense than ``min_active_density`` are dropped. Clips where too
    little remains active are treated as static and pass through unchanged.

    Args:
        frames: Camera frames in chronological order.
        motion_threshold: Minimum frame-center displacement in pixels.
        min_active_fraction: Minimum fraction of frames that must remain active
            for the clip to be treated as camera-moving.
        min_run_seconds: Minimum duration of an active camera-motion run.
        min_active_density: Minimum fraction of frames in the run that must be
            above the motion threshold.

    Returns:
        Active camera frames, or all frames for static clips.
    """
    if not frames:
        return []
    runs = _camera_runs(frames, motion_threshold, min_run_seconds, min_active_density)
    active = [frame for run in runs for frame in run]
    if len(active) / len(frames) < min_active_fraction:
        return list(frames)
    return active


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


def _frame_state(
    result: object,
    frame_shape: tuple[int, int],
) -> list[_TrackState]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xywh = boxes.xywh.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy()
    ids = boxes.id
    track_ids: list[int | None] = (
        [int(value) for value in ids.int().cpu().tolist()]
        if ids is not None
        else [None] * len(xywh)
    )
    frame_height, width = frame_shape
    return [
        _TrackState(
            track_id=track_id,
            x=float(x) / width,
            y=float(y) / frame_height,
            height=float(box_height) / frame_height,
            class_id=int(class_id),
        )
        for track_id, class_id, (x, y, _, box_height) in zip(track_ids, classes, xywh, strict=True)
    ]


def _reset_tracker(model: YOLO) -> None:
    predictor = getattr(model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) if predictor is not None else None
    if trackers:
        for tracker in trackers:
            tracker.reset()


def _track_weights(frames: Sequence[_FrameAnalysis]) -> dict[tuple[int, int], float]:
    """Weight person tracks by how long they persist relative to the clip median."""
    lengths: Counter[tuple[int, int]] = Counter()
    for frame in frames:
        for track in frame.tracks:
            if track.track_id is not None and track.class_id == _PERSON_CLASS:
                lengths[(frame.shot, track.track_id)] += 1
    if not lengths:
        return {}
    median = max(1.0, float(np.median(list(lengths.values()))))
    return {key: min(1.0, count / median) for key, count in lengths.items()}


def _frame_activity(
    frame: _FrameAnalysis,
    previous: dict[int, _TrackState],
    weights: dict[tuple[int, int], float],
) -> tuple[float, float]:
    """Return camera-compensated track motion and per-track pairwise closing."""
    width, height = frame.width, frame.height
    warp = frame.camera.warp
    current: dict[int, tuple[_TrackState, float]] = {}
    for track in frame.tracks:
        if track.track_id is None or track.class_id != _PERSON_CLASS:
            continue
        weight = weights.get((frame.shot, track.track_id), 0.0)
        if weight > 0.0:
            current[track.track_id] = (track, weight)

    motion = 0.0
    for track_id, (track, weight) in current.items():
        old = previous.get(track_id)
        if old is None:
            continue
        warped = warp @ np.array([old.x * width, old.y * height, 1.0], dtype=np.float64)
        dx = track.x * width - warped[0]
        dy = track.y * height - warped[1]
        box_height = max((old.height + track.height) * height / 2.0, 1.0)
        motion += weight * float(np.hypot(dx, dy) / box_height)

    closing = 0.0
    track_ids = list(current)
    for position, track_a in enumerate(track_ids):
        box_a, weight_a = current[track_a]
        ax, ay = box_a.x * width, box_a.y * height
        ah = max(box_a.height * height, 1.0)
        for track_b in track_ids[position + 1 :]:
            box_b, weight_b = current[track_b]
            bx, by = box_b.x * width, box_b.y * height
            bh = max(box_b.height * height, 1.0)
            distance = float(np.hypot(ax - bx, ay - by) / max((ah + bh) / 2.0, 1.0))
            old_a = previous.get(track_a)
            old_b = previous.get(track_b)
            if old_a is None or old_b is None:
                continue
            warped_a = warp @ np.array([old_a.x * width, old_a.y * height, 1.0])
            warped_b = warp @ np.array([old_b.x * width, old_b.y * height, 1.0])
            previous_height = max(
                (old_a.height + old_b.height) * height / 2.0,
                1.0,
            )
            previous_distance = float(
                np.hypot(warped_a[0] - warped_b[0], warped_a[1] - warped_b[1]) / previous_height
            )
            if previous_distance < 2.5:
                closing += max(0.0, previous_distance - distance) * weight_a * weight_b
    # Average per tracked person so sideline crowds cannot dominate the score.
    closing = closing / max(1, len(current))
    return motion, closing


def _activity_scores(
    frames: Sequence[_FrameAnalysis],
    weights: dict[tuple[int, int], float],
) -> dict[int, tuple[float, float]]:
    """Compute per-frame motion and closing scores across all analysed frames."""
    scores: dict[int, tuple[float, float]] = {}
    previous: dict[int, _TrackState] = {}
    previous_shot = -1
    for frame in frames:
        if frame.shot != previous_shot:
            previous = {}
        motion, closing = _frame_activity(frame, previous, weights)
        scores[frame.camera.index] = (motion, closing)
        previous = {
            track.track_id: track
            for track in frame.tracks
            if track.track_id is not None and track.class_id == _PERSON_CLASS
        }
        previous_shot = frame.shot
    return scores


def _smooth_scores(
    scores: np.ndarray,
    times: np.ndarray,
    smoothing_seconds: float,
) -> np.ndarray:
    """Gaussian-smooth scores over time with the given sigma in seconds."""
    if smoothing_seconds <= 0 or len(scores) < 2:
        return scores
    deltas = times[:, None] - times[None, :]
    kernel = np.exp(-0.5 * (deltas / smoothing_seconds) ** 2)
    return (kernel @ scores) / np.maximum(kernel.sum(axis=1), 1e-12)


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    scale = float(np.percentile(scores, 95))
    return scores / scale if scale > 0 else np.zeros_like(scores)


def _prominence(signal: np.ndarray, index: int) -> float:
    peak = float(signal[index])
    left = peak
    cursor = index - 1
    while cursor >= 0 and signal[cursor] <= peak:
        left = min(left, float(signal[cursor]))
        cursor -= 1
    right = peak
    cursor = index + 1
    while cursor < len(signal) and signal[cursor] <= peak:
        right = min(right, float(signal[cursor]))
        cursor += 1
    return peak - max(left, right)


def _local_peaks(signal: np.ndarray) -> list[tuple[int, float]]:
    peaks: list[tuple[int, float]] = []
    for index in range(1, len(signal) - 1):
        if signal[index] > signal[index - 1] and signal[index] >= signal[index + 1]:
            peaks.append((index, _prominence(signal, index)))
    return peaks


def _combined_scores(
    candidates: Sequence[_FrameAnalysis],
    activities: dict[int, tuple[float, float]],
    settings: VideoSettings,
) -> np.ndarray:
    times = np.array([frame.camera.timestamp for frame in candidates], dtype=np.float64)
    motion = np.array(
        [activities[frame.camera.index][0] for frame in candidates],
        dtype=np.float64,
    )
    closing = np.array(
        [activities[frame.camera.index][1] for frame in candidates],
        dtype=np.float64,
    )
    motion = _smooth_scores(motion, times, settings.motion_smoothing_seconds)
    closing = _smooth_scores(closing, times, settings.motion_smoothing_seconds)
    return _normalize_scores(motion) + _normalize_scores(closing)


def _select_indices(
    candidates: Sequence[_FrameAnalysis],
    signal: np.ndarray,
    settings: VideoSettings,
) -> list[int]:
    if len(candidates) == 0 or not np.any(signal > 0):
        return []
    times = np.array([frame.camera.timestamp for frame in candidates], dtype=np.float64)
    peaks = _local_peaks(signal)
    if not peaks:
        return []
    max_prominence = max(prominence for _, prominence in peaks)
    if max_prominence <= 0:
        return []
    ranked = sorted(
        peaks,
        key=lambda peak: peak[1] * float(signal[peak[0]]),
        reverse=True,
    )
    kept: list[int] = []
    for index, prominence in ranked:
        if prominence < _PEAK_PROMINENCE_FRACTION * max_prominence:
            continue
        if any(abs(times[index] - times[other]) < _PEAK_MIN_GAP_SECONDS for other in kept):
            continue
        kept.append(index)
    bursts: list[tuple[int, int]] = []
    for peak_index in sorted(kept):
        threshold = _BURST_FRACTION * float(signal[peak_index])
        low = peak_index
        while low > 0 and signal[low - 1] >= threshold:
            low -= 1
        high = peak_index
        while high < len(signal) - 1 and signal[high + 1] >= threshold:
            high += 1
        bursts.append((low, high))
    bursts.sort()
    merged: list[tuple[int, int]] = []
    for low, high in bursts:
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    step = 1.0 / settings.activity_selection_fps
    selected: list[int] = []
    for low, high in merged:
        last_time: float | None = None
        for position in range(low, high + 1):
            timestamp = float(times[position])
            if last_time is None or timestamp - last_time >= step - 1e-9:
                selected.append(candidates[position].camera.index)
                last_time = timestamp
    return selected


def _analyse_frames(source: Path, settings: VideoSettings) -> list[_FrameAnalysis]:
    model = YOLO(settings.model)
    device = resolve_device(settings.device)
    frames: list[_FrameAnalysis] = []
    shot = 0
    for frame, image, is_cut in _iter_gmc_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if is_cut:
            _reset_tracker(model)
            shot += 1
        result = model.track(
            image,
            persist=True,
            tracker=settings.tracker,
            conf=settings.confidence,
            device=device,
            verbose=False,
        )[0]
        frames.append(
            _FrameAnalysis(
                camera=frame,
                width=image.shape[1],
                height=image.shape[0],
                shot=shot,
                tracks=tuple(_frame_state(result, image.shape[:2])),
            )
        )
    return frames


def select_major_frames(
    source: Path,
    output_dir: Path,
    settings: VideoSettings,
) -> list[SelectedFrame]:
    """Select and save main frames from camera windows using tracked people activity.

    Camera motion shortlists candidate frames (or passes all frames for static
    clips). Persistent person tracks are scored by camera-compensated motion and
    per-track pairwise closing; the resulting activity peaks define bursts, and frames are
    sampled densely across those bursts instead of spreading over the whole clip.

    Args:
        source: Input video clip.
        output_dir: Directory for selected full-resolution JPEG frames.
        settings: Video preprocessing and model settings.

    Returns:
        Saved frames with timestamps in chronological order.

    Raises:
        FileNotFoundError: If the source clip does not exist.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    frames = _analyse_frames(source, settings)
    candidate_indices = {
        frame.index
        for frame in shortlist_camera_frames(
            [frame.camera for frame in frames],
            min_run_seconds=settings.camera_min_run_seconds,
            min_active_density=_CAMERA_MIN_WINDOW_DENSITY,
        )
    }
    candidates = [frame for frame in frames if frame.camera.index in candidate_indices]
    weights = _track_weights(frames)
    activities = _activity_scores(frames, weights)
    signal = _combined_scores(candidates, activities, settings)
    selected = _select_indices(candidates, signal, settings)

    selected_set = set(selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[SelectedFrame] = []
    frame_times = {frame.camera.index: frame.camera.timestamp for frame in frames}
    for index, _, image in iter_video_frames(
        source,
        target_fps=settings.analysis_fps,
        max_seconds=settings.max_seconds,
    ):
        if index not in selected_set:
            continue
        timestamp = frame_times[index]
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
