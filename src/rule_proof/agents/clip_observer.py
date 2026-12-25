from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant"
CLIP_OBSERVER_DESCRIPTION = "Establish exactly what happened in the play from the supplied frames."
CLIP_OBSERVER_INSTRUCTIONS = (
    "Establish exactly what happened from the supplied frames and report the visible "
    "evidence in one clear chronological account covering every frame. Frames arrive "
    "in consecutive bursts at regular intervals, with gaps between bursts; use "
    "timestamps to connect them, do not treat frames across a gap as consecutive or "
    "invent events, and say so if a gap matters.\n\n"
    "Lead with the action: who does what to whom, where the ball or object is, what "
    "changes next, and the outcome. Give the visible setting and where participants "
    "and the ball or object are relative to visible markings or boundaries. Report body "
    "positions, movement, and all visible contact: who contacts whom, which body parts "
    "touch, who moves into contact, whether either participant is playing the ball or "
    "object, whether contact is before, as, or after the ball arrives, and how it "
    "affects movement. Note occlusion, blur, or unclear details instead of guessing, "
    "and ignore scoreboards, overlays, crowd, and sideline personnel unless they "
    "obscure play.\n\n"
    "Identify participants by visible team, role, number, or appearance; no outside "
    "knowledge or guesses. Report only visible facts; no rules, penalties, flags, or "
    "judgments."
)
CLIP_OBSERVER_QUESTION = "What happened in this play?"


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
            "One clear chronological account of what visibly happens across all supplied frames."
        ),
        output_schema=ClipFacts,
        telemetry=False,
    )
