from pathlib import Path

import numpy as np
import pytest

from rule_proof.services import video_processor
from rule_proof.services.video_processor import (
    CameraFrame,
    VideoProcessingError,
    _frame_activity,
    _FrameAnalysis,
    _select_indices,
    _track_weights,
    _TrackState,
    image_data_url,
    iter_camera_frames,
    iter_video_frames,
    resolve_device,
    select_major_frames,
    shortlist_camera_frames,
)
from rule_proof.settings import VideoSettings


def test_image_data_url_encodes_jpg(tmp_path: Path) -> None:
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"abc")

    assert image_data_url(image) == "data:image/jpeg;base64,YWJj"


def test_image_data_url_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Image not found"):
        image_data_url(tmp_path / "missing.jpg")


def test_image_data_url_rejects_unsupported_format(tmp_path: Path) -> None:
    image = tmp_path / "frame.bmp"
    image.write_bytes(b"abc")

    with pytest.raises(ValueError, match="Unsupported image format"):
        image_data_url(image)


class _FakeGMC:
    warps: list[np.ndarray] = []

    def __init__(self, method: str | None = None, downscale: int = 1) -> None:
        assert method == "orb"
        assert downscale == 2
        self._index = 0

    def apply(self, image: np.ndarray) -> np.ndarray:
        warp = self.warps[self._index]
        self._index += 1
        return warp


def test_iter_camera_frames_attaches_warps_and_motion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = np.zeros((20, 40, 3), dtype=np.uint8)
    second = np.ones((20, 40, 3), dtype=np.uint8)
    shift = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -2.0]])
    _FakeGMC.warps = [np.eye(2, 3), shift]
    monkeypatch.setattr(video_processor, "GMC", _FakeGMC)
    monkeypatch.setattr(video_processor, "_detect_scene_cuts", lambda *args: set())
    monkeypatch.setattr(
        video_processor,
        "iter_video_frames",
        lambda *args, **kwargs: iter([(0, 0.0, first), (1, 0.1, second)]),
    )

    frames = list(iter_camera_frames(tmp_path / "clip.mp4", target_fps=30.0, max_seconds=30.0))

    assert [(frame.index, frame.timestamp) for frame in frames] == [(0, 0.0), (1, 0.1)]
    assert np.array_equal(frames[0].warp, np.eye(2, 3))
    assert np.array_equal(frames[1].warp, shift)
    assert frames[0].camera_motion == pytest.approx(0.0)
    assert frames[1].camera_motion == pytest.approx(np.hypot(4.0, -2.0))


def test_shortlist_camera_frames_keeps_active_cluster() -> None:
    frames = [
        CameraFrame(index=index, timestamp=index / 30, warp=np.eye(2, 3), camera_motion=motion)
        for index, motion in enumerate([0.1, 0.2, 10.0, 12.0])
    ]

    selected = shortlist_camera_frames(frames, min_run_seconds=0.0)

    assert [frame.index for frame in selected] == [2, 3]


def test_shortlist_camera_frames_returns_all_for_mostly_static_clip() -> None:
    frames = [
        CameraFrame(
            index=index,
            timestamp=index / 30,
            warp=np.eye(2, 3),
            camera_motion=0.5 if index < 18 else 12.0,
        )
        for index in range(20)
    ]

    assert shortlist_camera_frames(frames) == frames


def test_shortlist_camera_frames_drops_short_motion_runs() -> None:
    motion = [0.0] * 60
    motion[10:22] = [10.0] * 12
    motion[45] = 20.0
    frames = [
        CameraFrame(index=index, timestamp=index / 30, warp=np.eye(2, 3), camera_motion=value)
        for index, value in enumerate(motion)
    ]

    selected = shortlist_camera_frames(frames)

    assert [frame.index for frame in selected] == list(range(10, 22))


def test_shortlist_camera_frames_drops_sparse_shake_window() -> None:
    motion = [0.0] * 90
    for index in range(10, 40, 4):
        motion[index] = 10.0
    for index in range(50, 80):
        motion[index] = 10.0
    frames = [
        CameraFrame(index=index, timestamp=index / 30, warp=np.eye(2, 3), camera_motion=value)
        for index, value in enumerate(motion)
    ]

    selected = shortlist_camera_frames(frames)

    assert [frame.index for frame in selected] == list(range(50, 80))


def test_shortlist_camera_frames_returns_all_when_motion_uniform() -> None:
    frames = [
        CameraFrame(index=index, timestamp=index / 30, warp=np.eye(2, 3), camera_motion=0.0)
        for index in range(3)
    ]

    assert shortlist_camera_frames(frames) == frames


def test_frame_activity_compensates_camera_pan_using_box_height() -> None:
    warp = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    frame = _FrameAnalysis(
        camera=CameraFrame(index=1, timestamp=0.1, warp=warp, camera_motion=10.0),
        width=100,
        height=100,
        shot=0,
        tracks=(_TrackState(track_id=1, x=0.3, y=0.5, height=0.2),),
    )
    previous = {1: _TrackState(track_id=1, x=0.2, y=0.5, height=0.2)}

    motion, closing = _frame_activity(frame, previous, {(0, 1): 1.0})

    assert motion == pytest.approx(0.0)
    assert closing == pytest.approx(0.0)


def test_frame_activity_measures_pairwise_closing() -> None:
    frame = _FrameAnalysis(
        camera=CameraFrame(index=1, timestamp=0.1, warp=np.eye(2, 3), camera_motion=0.0),
        width=100,
        height=100,
        shot=0,
        tracks=(
            _TrackState(track_id=1, x=0.35, y=0.5, height=0.2),
            _TrackState(track_id=2, x=0.65, y=0.5, height=0.2),
        ),
    )
    previous = {
        1: _TrackState(track_id=1, x=0.3, y=0.5, height=0.2),
        2: _TrackState(track_id=2, x=0.7, y=0.5, height=0.2),
    }

    motion, closing = _frame_activity(frame, previous, {(0, 1): 1.0, (0, 2): 1.0})

    assert motion == pytest.approx(0.5)
    assert closing == pytest.approx(0.25)


def test_track_weights_downweights_short_tracks() -> None:
    frames = []
    for index in range(4):
        tracks = [_TrackState(track_id=1, x=0.5, y=0.5, height=0.2)]
        if index == 0:
            tracks.append(_TrackState(track_id=2, x=0.2, y=0.2, height=0.05))
        frames.append(
            _FrameAnalysis(
                camera=CameraFrame(
                    index=index, timestamp=index / 30, warp=np.eye(2, 3), camera_motion=0.0
                ),
                width=100,
                height=100,
                shot=0,
                tracks=tuple(tracks),
            )
        )

    weights = _track_weights(frames)

    assert weights == {(0, 1): 1.0, (0, 2): 0.4}


def test_select_indices_samples_activity_burst() -> None:
    times = np.arange(30) / 10.0
    candidates = [
        _FrameAnalysis(
            camera=CameraFrame(
                index=index, timestamp=float(timestamp), warp=np.eye(2, 3), camera_motion=0.0
            ),
            width=100,
            height=100,
            shot=0,
            tracks=(),
        )
        for index, timestamp in enumerate(times)
    ]
    signal = np.zeros(len(candidates))
    signal[10:14] = 1.0
    settings = VideoSettings(
        _env_file=None,  # type: ignore[arg-type]
        motion_smoothing_seconds=0.0,
        activity_burst_fraction=0.7,
        activity_selection_fps=10.0,
    )

    selected = _select_indices(candidates, signal, settings)

    assert selected == [10, 11, 12, 13]


def test_select_indices_returns_empty_without_activity() -> None:
    candidates = [
        _FrameAnalysis(
            camera=CameraFrame(index=0, timestamp=0.0, warp=np.eye(2, 3), camera_motion=0.0),
            width=100,
            height=100,
            shot=0,
            tracks=(),
        )
    ]
    settings = VideoSettings(_env_file=None)  # type: ignore[arg-type]

    assert _select_indices(candidates, np.zeros(1), settings) == []


def test_select_major_frames_saves_burst_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    output_dir = tmp_path / "frames"
    positions = [0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 0.9, 0.9, 0.9]
    frames = [
        _FrameAnalysis(
            camera=CameraFrame(
                index=index,
                timestamp=index / 10.0,
                warp=np.eye(2, 3),
                camera_motion=10.0,
            ),
            width=100,
            height=100,
            shot=0,
            tracks=(_TrackState(track_id=1, x=position, y=0.5, height=0.2),),
        )
        for index, position in enumerate(positions)
    ]
    images = [np.full((4, 4, 3), index, dtype=np.uint8) for index in range(len(frames))]
    settings = VideoSettings(
        _env_file=None,  # type: ignore[arg-type]
        motion_smoothing_seconds=0.0,
        activity_burst_fraction=0.7,
        activity_selection_fps=10.0,
    )
    monkeypatch.setattr(video_processor, "_analyse_frames", lambda *args: frames)
    monkeypatch.setattr(
        video_processor,
        "iter_video_frames",
        lambda *args, **kwargs: iter(
            (frame.camera.index, frame.camera.timestamp, image)
            for frame, image in zip(frames, images, strict=True)
        ),
    )

    saved = select_major_frames(source, output_dir, settings)

    assert [frame.index for frame in saved] == [5, 6, 7, 8]
    assert all(frame.path.is_file() for frame in saved)


def test_resolve_device_uses_explicit_value() -> None:
    assert resolve_device("cpu") == "cpu"


def test_iter_video_frames_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(VideoProcessingError, match="Could not open video"):
        list(iter_video_frames(tmp_path / "missing.mp4", target_fps=30.0, max_seconds=30.0))
