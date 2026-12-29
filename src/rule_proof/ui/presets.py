PRESET_QUESTIONS: tuple[str, ...] = (
    "Should there have been a penalty?",
    "Is this a touchdown?",
    "Was it a catch?",
    "Was it a fumble?",
    "Did they get the first down?",
    "What penalty applies?",
    "Was it a hip-drop tackle?",
    "Was there forcible contact to the head or neck?",
    "Was it roughing the passer?",
    "Was it a hit on a defenseless player?",
)

DEFAULT_QUESTION = PRESET_QUESTIONS[0]

RULE_EXPERT_SUGGESTIONS: tuple[str, ...] = (
    "What is a hip-drop tackle?",
    "When is pass interference called?",
    "What makes a catch complete?",
    "What is roughing the passer?",
    "How does a fumble recovery work?",
)

VIDEO_TYPES = ("mp4", "mov", "webm")
VIDEO_EXTENSIONS = tuple(f".{extension}" for extension in VIDEO_TYPES)
VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}
