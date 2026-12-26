PRESET_QUESTIONS: tuple[str, ...] = (
    "Was there a foul on this play?",
    "What penalty applies?",
    "Was this a hip-drop tackle?",
    "Was there forcible contact to the head or neck?",
    "Was the passer hit after throwing?",
    "Was it a defenseless player hit?",
)

DEFAULT_QUESTION = PRESET_QUESTIONS[0]

VIDEO_TYPES = ("mp4", "mov", "webm")
VIDEO_EXTENSIONS = tuple(f".{extension}" for extension in VIDEO_TYPES)
VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}
