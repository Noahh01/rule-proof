import base64
import shutil
import subprocess
from pathlib import Path

DEFAULT_FRAME_FPS = 5.0
DEFAULT_FRAME_MAX_HEIGHT = 720
DEFAULT_FRAME_MAX_SECONDS = 15.0

_IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be processed with ffmpeg."""


def extract_frames(
    source: Path,
    output_dir: Path,
    *,
    fps: float = DEFAULT_FRAME_FPS,
    max_height: int = DEFAULT_FRAME_MAX_HEIGHT,
    max_seconds: float = DEFAULT_FRAME_MAX_SECONDS,
) -> list[Path]:
    """Extract evenly spaced JPEG frames from a local video.

    Args:
        source: Input video path.
        output_dir: Directory to write frame images into.
        fps: Frames per second to extract.
        max_height: Maximum output frame height in pixels; smaller videos are kept.
        max_seconds: Maximum clip duration to extract.

    Returns:
        Extracted frame paths in chronological order.

    Raises:
        FileNotFoundError: If the source video does not exist.
        ValueError: If parameters are invalid.
        VideoProcessingError: If ffmpeg is unavailable, fails, or yields no frames.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if max_height <= 0:
        raise ValueError("max_height must be positive")
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    if shutil.which("ffmpeg") is None:
        raise VideoProcessingError("ffmpeg is not installed or not on PATH")

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-t",
        f"{max_seconds:g}",
        "-i",
        str(source),
        "-vf",
        f"fps={fps:g},scale=-2:'min({max_height},ih)'",
        "-q:v",
        "2",
        str(output_dir / "frame_%06d.jpg"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or "unknown error"
        raise VideoProcessingError(f"ffmpeg failed: {detail}")
    frames = sorted(output_dir.glob("frame_*.jpg"))
    if not frames:
        raise VideoProcessingError("ffmpeg produced no frames")
    return frames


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
