import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from rule_proof.services import video_processor
from rule_proof.services.video_processor import (
    VideoProcessingError,
    encode_jpeg,
    iter_video_frames,
    jpeg_data_url,
    select_major_frames,
)
from rule_proof.settings import VideoSettings


def test_encode_jpeg_returns_jpeg_bytes() -> None:
    encoded = encode_jpeg(np.zeros((4, 4, 3), dtype=np.uint8))

    assert encoded.startswith(b"\xff\xd8")


def test_encode_jpeg_downscales_to_max_width() -> None:
    encoded = encode_jpeg(np.zeros((100, 200, 3), dtype=np.uint8), max_width=100)

    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (50, 100)


def test_jpeg_data_url_encodes_bytes() -> None:
    jpeg = encode_jpeg(np.zeros((4, 4, 3), dtype=np.uint8))

    assert jpeg_data_url(jpeg) == (
        f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode('ascii')}"
    )


def test_jpeg_data_url_downscales_to_max_width() -> None:
    jpeg = encode_jpeg(np.zeros((100, 200, 3), dtype=np.uint8))

    url = jpeg_data_url(jpeg, max_width=100)

    assert url.startswith("data:image/jpeg;base64,")
    payload = base64.b64decode(url.split(",", 1)[1])
    decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (50, 100)


def test_jpeg_data_url_rejects_invalid_bytes_when_downscaling() -> None:
    with pytest.raises(ValueError, match="decode JPEG"):
        jpeg_data_url(b"not-a-jpeg", max_width=100)


def test_select_major_frames_samples_whole_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    frames = [
        (index, index / 10.0, np.full((4, 8, 3), index, dtype=np.uint8)) for index in range(10)
    ]
    settings = VideoSettings(
        _env_file=None,  # type: ignore[arg-type]
        analysis_fps=10.0,
        selection_fps=5.0,
        observer_image_max_width=4,
    )
    monkeypatch.setattr(
        video_processor,
        "iter_video_frames",
        lambda *args, **kwargs: iter(frames),
    )

    selected = select_major_frames(source, settings)

    assert [frame.index for frame in selected] == [0, 2, 4, 6, 8]
    assert [frame.timestamp for frame in selected] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])
    assert all(frame.jpeg.startswith(b"\xff\xd8") for frame in selected)
    decoded = cv2.imdecode(
        np.frombuffer(selected[0].jpeg, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert decoded.shape[1] == 4
    assert not (tmp_path / "frames").exists()


def test_iter_video_frames_rejects_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(VideoProcessingError, match="Could not open video"):
        list(iter_video_frames(tmp_path / "missing.mp4", target_fps=30.0, max_window_seconds=15.0))


def test_select_major_frames_passes_clip_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    captured: dict[str, object] = {}
    frame = np.zeros((4, 8, 3), dtype=np.uint8)

    def fake_iter(source: Path, **kwargs: object) -> object:
        captured.update(kwargs)
        return iter([(0, 0.0, frame)])

    monkeypatch.setattr(video_processor, "iter_video_frames", fake_iter)
    settings = VideoSettings(_env_file=None, max_window_seconds=15.0)

    selected = select_major_frames(source, settings, start_seconds=2.0, end_seconds=7.5)

    assert captured == {
        "target_fps": settings.analysis_fps,
        "max_window_seconds": 15.0,
        "start_seconds": 2.0,
        "end_seconds": 7.5,
    }
    assert [frame.timestamp for frame in selected] == [0.0]


def test_select_major_frames_rejects_window_longer_than_cap(tmp_path: Path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    settings = VideoSettings(_env_file=None, max_window_seconds=10.0)

    with pytest.raises(ValueError, match="must not exceed 10"):
        select_major_frames(source, settings, end_seconds=10.1)


def test_select_major_frames_caches_by_clip_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    calls: list[tuple[float, float | None]] = []

    def fake_iter(source: Path, **kwargs: object) -> object:
        start = float(kwargs["start_seconds"])  # type: ignore[arg-type]
        end = kwargs["end_seconds"]
        calls.append((start, end if end is None else float(end)))  # type: ignore[arg-type]
        return iter([(0, start, frame)])

    monkeypatch.setattr(video_processor, "iter_video_frames", fake_iter)
    settings = VideoSettings(_env_file=None, max_window_seconds=15.0)

    first = select_major_frames(source, settings, start_seconds=1.0, end_seconds=3.0)
    second = select_major_frames(source, settings, start_seconds=1.0, end_seconds=3.0)
    third = select_major_frames(source, settings, start_seconds=2.0, end_seconds=4.0)

    assert calls == [(1.0, 3.0), (2.0, 4.0)]
    assert first == second
    assert first != third


def test_probe_video_duration_reads_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")

    class _Capture:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return 10.0 if prop == cv2.CAP_PROP_FPS else 30.0

        def release(self) -> None:
            pass

    monkeypatch.setattr(video_processor.cv2, "VideoCapture", lambda path: _Capture())

    assert video_processor.probe_video_duration(source) == 3.0
