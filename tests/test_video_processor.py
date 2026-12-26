import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from rule_proof.services import video_processor
from rule_proof.services.video_processor import (
    VideoProcessingError,
    image_data_url,
    iter_video_frames,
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


def test_image_data_url_downscales_to_max_width(tmp_path: Path) -> None:
    image = tmp_path / "frame.jpg"
    ok, encoded = cv2.imencode(".jpg", np.zeros((100, 200, 3), dtype=np.uint8))
    assert ok
    image.write_bytes(encoded.tobytes())

    url = image_data_url(image, max_width=100)

    assert url.startswith("data:image/jpeg;base64,")
    payload = base64.b64decode(url.split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (50, 100)


def test_select_major_frames_samples_whole_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    output_dir = tmp_path / "frames"
    frames = [
        (index, index / 10.0, np.full((4, 4, 3), index, dtype=np.uint8)) for index in range(10)
    ]
    settings = VideoSettings(
        _env_file=None,  # type: ignore[arg-type]
        analysis_fps=10.0,
        selection_fps=5.0,
    )
    monkeypatch.setattr(
        video_processor,
        "iter_video_frames",
        lambda *args, **kwargs: iter(frames),
    )

    saved = select_major_frames(source, output_dir, settings)

    assert [frame.index for frame in saved] == [0, 2, 4, 6, 8]
    assert all(frame.path.is_file() for frame in saved)


def test_iter_video_frames_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(VideoProcessingError, match="Could not open video"):
        list(iter_video_frames(tmp_path / "missing.mp4", target_fps=30.0, max_seconds=30.0))
