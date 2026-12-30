def format_timestamp(seconds: float) -> str:
    """Format a frame timestamp for display.

    Args:
        seconds: Time in seconds from clip start.

    Returns:
        Timestamp with two decimal places and an `s` suffix.
    """
    return f"{seconds:.2f}s"


def format_file_size(size_bytes: int) -> str:
    """Format a byte count for compact display.

    Args:
        size_bytes: File size in bytes.

    Returns:
        Human-readable size string.
    """
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def window_label(
    start_seconds: float,
    end_seconds: float,
    duration_seconds: float,
) -> str:
    """Format the selected action window for display.

    Args:
        start_seconds: Window start in seconds.
        end_seconds: Window end in seconds.
        duration_seconds: Full clip duration in seconds.

    Returns:
        Compact label such as `0.0s – 12.5s · 12.5s of 30s`.
    """
    start = max(0.0, float(start_seconds))
    end = max(start, float(end_seconds))
    duration = max(end, float(duration_seconds))
    return f"{start:.1f}s – {end:.1f}s · {end - start:.1f}s of {duration:g}s"
