from pathlib import Path
from types import SimpleNamespace

import pytest

from rule_proof.video import VideoProcessingError, prepare_video, video_data_url


def test_prepare_video_builds_expected_ffmpeg_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "processed.mp4"
    calls: list[list[str]] = []

    monkeypatch.setattr("rule_proof.video.shutil.which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        calls.append(command)
        Path(command[-1]).write_bytes(b"video")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.video.subprocess.run", fake_run)

    result = prepare_video(source, output)

    assert result == output
    assert len(calls) == 1
    command = calls[0]
    assert command[:4] == ["ffmpeg", "-y", "-hide_banner", "-loglevel"]
    assert command[command.index("-i") + 1] == str(source)
    assert command[command.index("-t") + 1] == "120"
    assert command[command.index("-vf") + 1] == "fps=2,scale=-2:720"
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-crf") + 1] == "28"
    assert "-an" in command
    assert command[-1] == str(output)
    assert output.read_bytes() == b"video"


def test_prepare_video_supports_custom_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "processed.mp4"
    calls: list[list[str]] = []

    monkeypatch.setattr("rule_proof.video.shutil.which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        calls.append(command)
        Path(command[-1]).write_bytes(b"video")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.video.subprocess.run", fake_run)

    prepare_video(source, output, fps=4, height=1080, max_seconds=30, crf=23)

    command = calls[0]
    assert command[command.index("-t") + 1] == "30"
    assert command[command.index("-vf") + 1] == "fps=4,scale=-2:1080"
    assert command[command.index("-crf") + 1] == "23"


def test_prepare_video_requires_existing_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video not found"):
        prepare_video(tmp_path / "missing.mp4", tmp_path / "out.mp4")


def test_prepare_video_rejects_same_source_and_output(tmp_path: Path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")

    with pytest.raises(ValueError, match="must differ"):
        prepare_video(source, source)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fps": 0},
        {"height": 0},
        {"max_seconds": 0},
        {"crf": 52},
    ],
)
def test_prepare_video_rejects_invalid_parameters(
    tmp_path: Path,
    kwargs: dict[str, float],
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")

    with pytest.raises(ValueError):
        prepare_video(source, tmp_path / "out.mp4", **kwargs)


def test_prepare_video_requires_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr("rule_proof.video.shutil.which", lambda name: None)

    with pytest.raises(VideoProcessingError, match="ffmpeg is not installed"):
        prepare_video(source, tmp_path / "out.mp4")


def test_prepare_video_reports_ffmpeg_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr("rule_proof.video.shutil.which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stderr="bad input")

    monkeypatch.setattr("rule_proof.video.subprocess.run", fake_run)

    with pytest.raises(VideoProcessingError, match="bad input"):
        prepare_video(source, tmp_path / "out.mp4")


def test_prepare_video_rejects_missing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    monkeypatch.setattr("rule_proof.video.shutil.which", lambda name: "/usr/bin/ffmpeg")

    def fake_run(
        command: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("rule_proof.video.subprocess.run", fake_run)

    with pytest.raises(VideoProcessingError, match="produced no output"):
        prepare_video(source, tmp_path / "out.mp4")


def test_video_data_url_encodes_mp4(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")

    assert video_data_url(video) == "data:video/mp4;base64,YWJj"


def test_video_data_url_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Video not found"):
        video_data_url(tmp_path / "missing.mp4")


def test_video_data_url_rejects_unsupported_format(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    video.write_bytes(b"abc")

    with pytest.raises(ValueError, match="Unsupported video format"):
        video_data_url(video)
