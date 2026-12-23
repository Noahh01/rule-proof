from pathlib import Path

from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import image_data_url

CLIP_OBSERVER_PROMPT = (
    "Describe exactly what visibly happens in the scene, in chronological order and one "
    "paragraph: each participant's actions and movement, and any physical contact—who "
    "makes contact with whom, which body parts are involved, and how it happens "
    "relative to the play. Identify participants consistently across frames, and note "
    "camera angle, occlusion, or frame limits when they affect what can be seen. Report "
    "visible contact directly even if it is brief, incidental, or partially obscured; "
    "never omit it or describe it as non-contact. Do not infer actions or contact "
    "between frames that are not visible. Never say there is no contact unless the "
    "relevant body parts are visibly separated; if contact status is unclear, say it is "
    "unclear rather than saying it did not happen. Report only visible facts; no rules "
    "or penalties."
)
CLIP_OBSERVER_QUESTION = "Describe exactly what visibly happens in this clip."


def build_clip_observer_message(frames: list[Path], *, fps: float) -> Message:
    """Build a user message with timestamped frame images.

    Args:
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.

    Returns:
        Agno user message containing timestamp labels and image parts.

    Raises:
        ValueError: If no frames are provided or fps is invalid.
    """
    if not frames:
        raise ValueError("No frames supplied")
    if fps <= 0:
        raise ValueError("fps must be positive")
    content: list[dict[str, object]] = []
    for index, frame_path in enumerate(frames):
        content.append({"type": "text", "text": f"[{index / fps:.1f}s]"})
        content.append({"type": "image_url", "image_url": {"url": image_data_url(frame_path)}})
    content.append({"type": "text", "text": CLIP_OBSERVER_QUESTION})
    return Message(role="user", content=content)


def build_clip_observer_agent(model: OpenAIChat) -> Agent:
    """Build the Agno clip observer agent.

    Args:
        model: Agno chat model used for observation.

    Returns:
        Configured Agno agent with structured clip-facts output.
    """
    return Agent(
        name="clip_observer",
        model=model,
        instructions=[CLIP_OBSERVER_PROMPT],
        output_schema=ClipFacts,
        telemetry=False,
    )
