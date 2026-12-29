import torch


def select_device() -> str:
    """Return the best available torch device.

    Returns:
        ``cuda`` when available, else ``mps`` when available, else ``cpu``.
    """
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
