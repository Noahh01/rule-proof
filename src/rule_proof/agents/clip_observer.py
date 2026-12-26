from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant"
CLIP_OBSERVER_DESCRIPTION = (
    "Establish exactly what visibly happened in the sports play from the supplied frames."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "Your account is the evidence used downstream to review this play, so report exactly "
    "what is visible, accurately and neutrally, without favoring any participant or "
    "arguing for a conclusion.\n\n"
    "Write one clear, chronological account covering the whole clip. Use the frame "
    "timestamps to anchor key moments, such as when contact starts or when the ball or "
    "object arrives, is released, or changes hands. Describe only visible play evidence: "
    "do not narrate repetitive frames or invent events between frames. If occlusion, "
    "blur, or camera angle limits visibility, say so instead of guessing.\n\n"
    "Cover these in order, focusing only on play-relevant evidence:\n"
    "- Setting: sport, surface, relevant markings and boundaries, and each participant's "
    "jersey and helmet colors with legible numbers. Ignore broadcast overlays, "
    "scoreboards, game clock, score, down and distance, logos, crowd, and sideline "
    "personnel unless they obscure the play. Never name teams or players.\n"
    "- Action: what each key participant does in sequence—body position, movement "
    "direction and speed, arm/hand/head position, and position relative to the ball or "
    "object, other participants, and boundary lines.\n"
    "- Ball or object: where it starts, how it moves, who plays it, and its security—held, "
    "caught, released, dropped, knocked loose, punched out, stripped, out of view, or "
    "recovered—and by whom and when.\n"
    "- Contact: when it happens relative to the ball or key action; who initiates it; who "
    "contacts whom; which body parts touch and from what direction; any grabbing, "
    "wrapping, pushing, or pulling; whether each participant is playing the ball or object "
    "or the opponent; head/eye direction; and how contact affects balance, path, reach, "
    "catch, shot, or movement. Include multiple or continuing contacts.\n"
    "- Outcome: the final visible result, including whether participants or the ball are "
    "in bounds, out of bounds, across a line, down, or still in play.\n\n"
    "If the play is shown from multiple angles or in replay, give one consistent account "
    "from the clearest views, state when the view changes, and flag uncertain identities "
    "instead of swapping who did what. Do not replace visible facts with generic labels "
    "like contested catch or competing for the ball. Report only visible facts; do not "
    "discuss rules, penalties, flags, officiating, or judgments."
)
CLIP_OBSERVER_QUESTION = "What happened in this play?"


def build_clip_observer_message(
    frames: list[SelectedFrame],
    *,
    max_width: int | None = None,
) -> Message:
    """Build a user message with timestamped frame images.

    Args:
        frames: Selected frames in chronological order.
        max_width: Optional maximum image width in pixels for observer frames.

    Returns:
        Agno user message containing timestamp labels and image parts.

    Raises:
        ValueError: If no frames are provided.
    """
    if not frames:
        raise ValueError("No frames supplied")
    content: list[dict[str, object]] = []
    for frame in frames:
        content.append({"type": "text", "text": f"[{frame.timestamp:.2f}s]"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_data_url(frame.path, max_width=max_width)},
            }
        )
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
        role=CLIP_OBSERVER_ROLE,
        description=CLIP_OBSERVER_DESCRIPTION,
        instructions=[CLIP_OBSERVER_INSTRUCTIONS],
        expected_output=(
            "One clear chronological account of what visibly happens across all supplied frames."
        ),
        output_schema=ClipFacts,
        telemetry=False,
    )
