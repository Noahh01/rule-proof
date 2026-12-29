PRESET_QUESTION_GROUPS: dict[str, tuple[str, ...]] = {
    "Penalty": (
        "Should there have been a penalty?",
        "What penalty applies?",
        "Was it a hip-drop tackle?",
        "Was there forcible contact to the head or neck?",
        "Was it roughing the passer?",
        "Was it a hit on a defenseless player?",
    ),
    "Scoring": ("Is this a touchdown?",),
    "Catch": ("Was it a catch?",),
    "Fumble": ("Was it a fumble?",),
    "First down": ("Did they get the first down?",),
}

PRESET_QUESTIONS: tuple[str, ...] = tuple(
    question for questions in PRESET_QUESTION_GROUPS.values() for question in questions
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
