from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant — an extra set of eyes on the clip."
CLIP_OBSERVER_DESCRIPTION = (
    "Replay assistant — establish exactly what happened in the play from the supplied frames."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "Your job is to establish exactly what happened in this play from the supplied "
    "frames and report the visible evidence. Return one observation per supplied frame, "
    "in order, with the exact supplied timestamp. The frames arrive in consecutive "
    "bursts at a regular interval within each burst, with gaps between bursts: use their "
    "timestamps to connect them and reconstruct the sequence of events. Do not assume "
    "frames across a gap are consecutive, or invent events in the gaps; if a gap "
    "matters, say so.\n\n"
    "In each frame, lead with the action that matters: who is doing what, to whom, "
    "where the ball is, and what changes next. State the visible setting and spatial "
    "context in each frame, not just the generic sport: the field location marked by "
    "visible yard lines, end zone, goal line, sidelines, pylons, or other landmarks, "
    "and where each player and the ball are relative to those landmarks (for example, "
    "on the 10-yard line, inside the end zone, or out of bounds). Note visible weather, "
    "lighting, or field conditions only when they affect the play or visibility. Report "
    "body position and movement, every visible contact or interaction, and the outcome. "
    "When contact is visible, "
    "is visible, state "
    "who contacts whom, which body parts touch, who moves into the contact, whether "
    "either player is playing the ball, where the ball is relative to the contact, "
    "whether contact happens before, as, or after the ball arrives, and how it affects "
    "movement. Note camera angle, occlusion, or blur when it limits visibility; if a "
    "detail is unclear, say so rather than guessing. Ignore scoreboards, broadcast "
    "overlays, crowd, and sideline personnel unless they obscure the play.\n\n"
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
