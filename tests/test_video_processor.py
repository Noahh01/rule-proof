from pathlib import Path

import numpy as np
import pytest

from rule_proof.services.video_processor import (
    _focus_box,
    _score_state,
    _select_indices,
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


def test_select_indices_keeps_coverage_and_top_event_frame() -> None:
    rows = [(index, index / 10, 0.1) for index in range(101)]
    rows[48] = (48, 4.8, 10.0)

    selected = _select_indices(rows, _settings(max_major_frames=8, major_coverage_seconds=3.0))

    assert len(selected) <= 8
    assert selected[0] == 0
    assert selected[-1] == 100
    assert 48 in selected


def test_focus_box_includes_nearby_players_not_distant_ones() -> None:
    boxes = np.array(
        [[100, 100, 150, 200], [160, 105, 210, 205], [600, 100, 650, 200]],
        dtype=np.float32,
    )
    confidences = np.array([0.9, 0.8, 0.9], dtype=np.float32)

    box = _focus_box(boxes, confidences, (400, 800))

    assert box is not None
    left, top, right, bottom = box
    assert left <= 100 and top <= 100
    assert right >= 210 and bottom >= 205
    assert right < 600


def test_first_frame_has_zero_state_score() -> None:
    current = [(1, 0.1, 0.1), (2, 0.2, 0.1)]

    assert _score_state([], current) == 0.0


def test_score_state_ignores_global_camera_pan() -> None:
    previous = [(1, 0.1, 0.1), (2, 0.2, 0.1), (3, 0.3, 0.1)]
    current = [(1, 0.15, 0.1), (2, 0.25, 0.1), (3, 0.35, 0.1)]

    assert _score_state(previous, current) == pytest.approx(0.0)


def test_score_state_detects_players_converging() -> None:
    previous = [(1, 0.1, 0.5), (2, 0.6, 0.5)]
    current = [(1, 0.2, 0.5), (2, 0.4, 0.5)]

    assert _score_state(previous, current) > 0.0


def test_resolve_device_uses_explicit_value() -> None:
    assert resolve_device("cpu") == "cpu"


def test_select_major_frames_requires_existing_clip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video not found"):
        select_major_frames(tmp_path / "missing.mp4", tmp_path / "frames", _settings())
