import base64
import shutil
import subprocess
from pathlib import Path

DEFAULT_VIDEO_FPS = 2.0
DEFAULT_VIDEO_HEIGHT = 720
DEFAULT_VIDEO_MAX_SECONDS = 120.0
DEFAULT_VIDEO_CRF = 28

_VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".mov": "video/mov",
    ".webm": "video/webm",
}


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be processed with ffmpeg."""


def prepare_video(
    source: Path,
    output: Path,
    *,
    fps: float = DEFAULT_VIDEO_FPS,
    height: int = DEFAULT_VIDEO_HEIGHT,
    max_seconds: float = DEFAULT_VIDEO_MAX_SECONDS,
    crf: int = DEFAULT_VIDEO_CRF,
) -> Path:
    """Transcode a local video to a model-friendly MP4 profile.

    Args:
        source: Input video path.
        output: Destination MP4 path.
        fps: Output frames per second.
        height: Output height in pixels; width keeps the input aspect ratio.
        max_seconds: Maximum clip duration to keep.
        crf: Constant rate factor for H.264 compression.

    Returns:
        Path to the processed video.

    Raises:
        FileNotFoundError: If the source video does not exist.
        ValueError: If parameters are invalid or paths are the same.
        VideoProcessingError: If ffmpeg is unavailable or fails.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    if output.resolve() == source.resolve():
        raise ValueError("Output path must differ from source video")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if height <= 0:
        raise ValueError("height must be positive")
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    if not 0 <= crf <= 51:
        raise ValueError("crf must be between 0 and 51")
    if shutil.which("ffmpeg") is None:
        raise VideoProcessingError("ffmpeg is not installed or not on PATH")

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-t",
        f"{max_seconds:g}",
        "-vf",
        f"fps={fps:g},scale=-2:{height}",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-an",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or "unknown error"
        raise VideoProcessingError(f"ffmpeg failed: {detail}")
    if not output.is_file() or output.stat().st_size == 0:
        raise VideoProcessingError("ffmpeg produced no output")
    return output


def video_data_url(path: Path) -> str:
    """Encode a local video as a base64 data URL for chat completions.

    Args:
        path: Local video path.

    Returns:
        Data URL containing the base64-encoded video.

    Raises:
        FileNotFoundError: If the video does not exist.
        ValueError: If the video format is unsupported.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    mime_type = _VIDEO_MIME_TYPES.get(path.suffix.lower())
    if mime_type is None:
        raise ValueError(f"Unsupported video format: {path.suffix or 'no extension'}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
