from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_PROMPT = (
    "Describe exactly what visibly happens in the scene, in chronological order and one "
    "paragraph. Explain the full action: who does what, how each participant moves, "
    "where any ball or object goes, and how the play unfolds and ends. Identify "
    "participants consistently across frames. Frames are sampled at irregular "
    "intervals; do not assume adjacent frames are consecutive, and use the timestamp "
    "labels to understand elapsed time. Note camera angle or occlusion when they affect "
    "what can be seen. If participants interact or make physical contact, state who "
    "contacts whom, which body parts are involved, what each is doing with their hands, "
    "arms, and head, whether they are playing the ball or object, and whether contact "
    "occurs before, as, or after the ball or object arrives; describe the result on "
    "their movement. Describe visible contact directly, but do not infer actions or "
    "contact between frames that are not visible. If a decisive detail is unclear, say "
    "which detail is unclear rather than guessing. Report only visible actions and "
    "physical facts. Do not mention rules, penalties, flags, officiating, legality, or "
    "whether you are judging them."
)
CLIP_OBSERVER_QUESTION = "Describe exactly what visibly happens in this clip."


def build_clip_observer_message(frames: list[SelectedFrame]) -> Message:
    """Build a user message with timestamped frame images.

    Args:
        frames: Selected frames in chronological order.

    Returns:
        Agno user message containing timestamp labels and image parts.

    Raises:
        ValueError: If no frames are provided.
    """
    if not frames:
        raise ValueError("No frames supplied")
    content: list[dict[str, object]] = []
    for frame in frames:
        content.append({"type": "text", "text": f"[{frame.timestamp:.1f}s]"})
        content.append({"type": "image_url", "image_url": {"url": image_data_url(frame.path)}})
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
