from pathlib import Path
from types import SimpleNamespace

import pytest

from rule_proof.services.video_processor import VideoProcessingError, extract_frames, image_data_url
from rule_proof.settings import VideoSettings


def _video_settings(**overrides: object) -> VideoSettings:
    return VideoSettings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_extract_frames_builds_expected_ffmpeg_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output_dir = tmp_path / "frames"
    calls: list[list[str]] = []

    monkeypatch.setattr(
        "rule_proof.services.video_processor.shutil.which", lambda name: "/usr/bin/ffmpeg"
    )

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        calls.append(command)
        pattern = Path(command[-1])
        for index in (1, 2):
            Path(str(pattern).replace("%06d", f"{index:06d}")).write_bytes(b"jpg")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.services.video_processor.subprocess.run", fake_run)

    frames = extract_frames(source, output_dir, _video_settings())

    assert len(frames) == 2
    assert frames[0].name == "frame_000001.jpg"
    assert frames[1].name == "frame_000002.jpg"
    command = calls[0]
    assert command[command.index("-i") + 1] == str(source)
    assert command[command.index("-t") + 1] == "15"
    assert command[command.index("-vf") + 1] == "fps=5,scale=-2:'min(720,ih)'"
    assert command[command.index("-q:v") + 1] == "2"
    assert command[-1].endswith("frame_%06d.jpg")


def test_extract_frames_supports_custom_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "rule_proof.services.video_processor.shutil.which", lambda name: "/usr/bin/ffmpeg"
    )

    def fake_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        Path(command[-1].replace("%06d", "000001")).write_bytes(b"jpg")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.services.video_processor.subprocess.run", fake_run)

    extract_frames(
        source,
        tmp_path / "frames",
        _video_settings(fps=4, max_height=480, max_seconds=10),
    )

    command = calls[0]
    assert command[command.index("-t") + 1] == "10"
    assert command[command.index("-vf") + 1] == "fps=4,scale=-2:'min(480,ih)'"


def test_extract_frames_requires_existing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video not found"):
        extract_frames(tmp_path / "missing.mp4", tmp_path / "frames", _video_settings())


def test_video_settings_rejects_invalid_fps() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        _video_settings(fps=0)


def test_extract_frames_requires_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr("rule_proof.services.video_processor.shutil.which", lambda name: None)

    with pytest.raises(VideoProcessingError, match="ffmpeg is not installed"):
        extract_frames(source, tmp_path / "frames", _video_settings())


def test_extract_frames_reports_ffmpeg_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr(
        "rule_proof.services.video_processor.shutil.which", lambda name: "/usr/bin/ffmpeg"
    )

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stderr="bad input")

    monkeypatch.setattr("rule_proof.services.video_processor.subprocess.run", fake_run)

    with pytest.raises(VideoProcessingError, match="bad input"):
        extract_frames(source, tmp_path / "frames", _video_settings())


def test_extract_frames_rejects_missing_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr(
        "rule_proof.services.video_processor.shutil.which", lambda name: "/usr/bin/ffmpeg"
    )

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.services.video_processor.subprocess.run", fake_run)

    with pytest.raises(VideoProcessingError, match="produced no frames"):
        extract_frames(source, tmp_path / "frames", _video_settings())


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
