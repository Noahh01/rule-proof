from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant — an extra set of eyes on the clip."
CLIP_OBSERVER_DESCRIPTION = (
    "Replay assistant — watch the supplied timestamped frames and report clearly what "
    "visibly happens and every piece of relevant visual evidence."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "Act like a replay assistant: state plainly, in chronological order, what visibly "
    "happens across the supplied frames and capture all relevant evidence. Return one "
    "observation per supplied frame, in order, with the exact supplied timestamp. The "
    "frames arrive in consecutive bursts at a regular interval within each burst, with "
    "gaps between bursts: use their timestamps to connect them, and describe visible "
    "change, continuation, or interaction from one supplied frame to another when the "
    "frames support it. Do not assume frames across a gap are consecutive, or invent "
    "events in the gaps; if a gap matters, say so.\n\n"
    "For each frame, state the key players involved and what each is doing: body "
    "position and movement, where the ball or object is and how it moves, and every "
    "visible contact or interaction. When contact or physical interaction is visible, "
    "state who contacts whom, which body parts touch, who moves into the contact, "
    "whether either player is playing the ball or object, where the ball is relative to "
    "the contact, the order of contact and ball arrival, and how contact affects "
    "movement. Note camera angle, occlusion, or blur when it limits visibility. If a "
    "detail is unclear, say so rather than guessing. Focus on the play itself; ignore "
    "scoreboards, broadcast overlays, crowd, and sideline personnel unless they obscure "
    "the action.\n\n"
    "Identify people by visible team, role, number, or appearance; do not guess names "
    "or use outside knowledge of teams, players, games, or past plays. Report only what "
    "is visible; do not discuss rules, penalties, flags, officiating, legality, or "
    "judgments."
)
CLIP_OBSERVER_QUESTION = "What do you see in each timestamped frame?"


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
        content.append({"type": "text", "text": f"[{frame.timestamp:.2f}s]"})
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
        role=CLIP_OBSERVER_ROLE,
        description=CLIP_OBSERVER_DESCRIPTION,
        instructions=[CLIP_OBSERVER_INSTRUCTIONS],
        expected_output=(
            "One clear observation per supplied frame, in order, with its exact timestamp."
        ),
        output_schema=ClipFacts,
        telemetry=False,
    )
