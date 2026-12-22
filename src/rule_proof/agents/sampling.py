CLIP_REVIEW_TEMPERATURE = 1.0
CLIP_REVIEW_TOP_P = 0.95
CLIP_REVIEW_EXTRA_BODY: dict[str, float | int] = {
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def clip_review_sampling_options(model: str) -> dict[str, object]:
    """Return sampling options recommended for clip-review calls on a model.

    Args:
        model: Model slug being called.

    Returns:
        Keyword arguments for the Agno chat model.
    """
    if "nemotron" in model:
        return {
            "temperature": 0.6,
            "top_p": 0.95,
            "extra_body": {"reasoning_effort": "low"},
        }
    if "glm" in model:
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "extra_body": {"reasoning_effort": "low"},
        }
    return {
        "temperature": CLIP_REVIEW_TEMPERATURE,
        "top_p": CLIP_REVIEW_TOP_P,
        "extra_body": CLIP_REVIEW_EXTRA_BODY,
    }
