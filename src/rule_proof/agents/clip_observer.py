from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant"
CLIP_OBSERVER_DESCRIPTION = (
    "Establish exactly what happened in the sports play from the supplied frames, detail by detail."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "Establish exactly what happened in this sports play from the supplied frames and "
    "report exactly what is visible in one clear, detailed, chronological account. "
    "Your observations will be used as evidence, so keep them precise, neutral, and "
    "unbiased: no favoritism, no arguing for a conclusion, and no dropping details "
    "because they complicate the story. Account for every supplied frame.\n\n"
    "Go step by step through the sequence and cover every visible detail:\n"
    "- Play context: the sport, playing surface, boundary markings and landmarks, "
    "each participant's team/uniform colors, legible numbers and roles, and where the "
    "ball or object starts. Ignore scoreboards, broadcast overlays, crowd, and sideline "
    "personnel unless they obscure the play.\n"
    "- Action: for each key participant, describe body position, stance, direction and "
    "speed of movement, arm/hand/head position, where they are relative to the ball or "
    "object and to other participants, and how the action develops from one frame to "
    "the next. State visible field position relative to markings, boundaries, and "
    "goal/end lines.\n"
    "- Ball or object: where it is and how it moves each step, who is playing it, and "
    "its security—held securely, caught, released, dropped, knocked loose, punched "
    "out, stripped, out of view, or recovered, and by whom.\n"
    "- Contact, if any: exactly when it happens relative to the ball or key action; who "
    "moves into contact and who initiates it; who contacts whom; which body parts "
    "touch (hands, arms, shoulder, helmet/head, chest, hips, legs) and from what "
    "direction (front, side, behind); arm/hand position and any grabbing, wrapping, or "
    "pushing; whether either participant is playing the ball or object; head/eye "
    "orientation; and how contact affects balance, path, reach, catch, shot, or "
    "movement. Report multiple or continuing contacts too.\n"
    "- Outcome and boundaries: what is visible at the end of the sequence and whether "
    "participants or the ball are in bounds, out of bounds, across a line, down, or "
    "still in play.\n\n"
    "Do not replace visible details with generic labels like contested catch or "
    "competing for the ball. If the same play is shown from multiple angles or in "
    "replay, give one consistent account from the clearest view, say when the view "
    "changes, and flag uncertain identities instead of flipping who did what. Identify "
    "participants by visible team, role, number, or appearance only when legible; "
    "never guess names or use outside knowledge. Note occlusion, blur, or camera angle "
    "when it limits visibility, and say when a detail is unclear instead of guessing. "
    "Report only visible facts; do not discuss rules, penalties, flags, officiating, "
    "legality, or judgments."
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
