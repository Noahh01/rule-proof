from pathlib import Path

import numpy as np
import pytest

from rule_proof.services.video_processor import (
    _motion_score,
    _select_indices,
    _TrackState,
    image_data_url,
    resolve_device,
    select_major_frames,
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


def _settings(**overrides: object) -> VideoSettings:
    return VideoSettings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_select_indices_focuses_budget_on_action_window() -> None:
    rows = [(index, index / 10, 0.0) for index in range(101)]
    for index in range(45, 56):
        rows[index] = (index, index / 10, 1.0)

    selected = _select_indices(
        rows,
        _settings(
            max_major_frames=10,
            min_major_gap=0.1,
            major_coverage_ratio=0.2,
            motion_smoothing_seconds=0.5,
        ),
    )

    assert len(selected) <= 10
    assert selected[0] == 0
    assert selected[-1] == 100
    assert len([index for index in selected if 45 <= index <= 55]) >= 6


def test_select_indices_falls_back_to_uniform_coverage_when_static() -> None:
    rows = [(index, index / 10, 0.0) for index in range(101)]

    selected = _select_indices(rows, _settings(max_major_frames=10, min_major_gap=0.1))

    assert len(selected) == 10
    assert selected[0] == 0
    assert selected[-1] == 100
    assert all(selected[index + 1] - selected[index] >= 1 for index in range(len(selected) - 1))


def test_first_frame_has_zero_motion_score() -> None:
    current = [_TrackState(track_id=1, x=0.1, y=0.1)]
    warp = np.eye(2, 3, dtype=np.float64)

    assert _motion_score([], current, warp, (100, 100)) == pytest.approx(0.0)


def test_motion_score_ignores_camera_pan_for_tracked_objects() -> None:
    warp = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    previous = [_TrackState(track_id=1, x=0.2, y=0.5)]
    current = [_TrackState(track_id=1, x=0.3, y=0.5)]

    assert _motion_score(previous, current, warp, (100, 100)) == pytest.approx(0.0)


def test_motion_score_includes_local_track_motion() -> None:
    warp = np.eye(2, 3, dtype=np.float64)
    previous = [_TrackState(track_id=1, x=0.2, y=0.5)]
    current = [_TrackState(track_id=1, x=0.3, y=0.5)]

    expected = (0.1 * 100.0) / np.hypot(100, 100)
    assert _motion_score(previous, current, warp, (100, 100)) == pytest.approx(expected)


def test_resolve_device_uses_explicit_value() -> None:
    assert resolve_device("cpu") == "cpu"


def test_select_major_frames_requires_existing_clip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video not found"):
        select_major_frames(tmp_path / "missing.mp4", tmp_path / "frames", _settings())
