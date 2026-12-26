from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_ROLE = "Replay assistant"
CLIP_OBSERVER_DESCRIPTION = (
    "Describe what visibly happens in the play and its environment from the frames."
)
CLIP_OBSERVER_INSTRUCTIONS = (
    "You are observing a sports play for downstream rule review. Report only visible evidence "
    "from the play and its environment; ignore everything outside the play, including "
    "broadcast score graphics, game clock, score, down and distance, logos, crowd, and "
    "sideline personnel unless they obscure the play. For the participants in the play, "
    "include team and player names if they are identifiable from the frames or shown on "
    "screen; otherwise identify them by jersey/helmet color and number. Never guess names.\n\n"
    "Write one clear, chronological account covering the whole clip. Use the frame timestamps "
    "to anchor key moments. Describe only what is visible: do not narrate repetitive frames, "
    "invent events between frames, or guess when occlusion, blur, or camera angle limits "
    "visibility—say when a detail is unclear.\n\n"
    "Focus on these, in order:\n"
    "- Environment: playing surface, relevant lines, markings, boundaries, goal/end lines, and "
    "landmarks, and where on them the play occurs.\n"
    "- Participants and positions: each key participant's team and name if known, jersey and "
    "helmet color, legible number, body position, movement direction and speed, "
    "arm/hand/head position, and where "
    "they are relative to the ball or object, other participants, and boundary lines.\n"
    "- Ball or object: where it starts, how it moves, who plays it, and its security—held, "
    "caught, released, dropped, knocked loose, punched out, stripped, out of view, or "
    "recovered—by whom and when.\n"
    "- Contact: when it happens relative to the ball or key action; who initiates it; who "
    "contacts whom; which body parts touch and from what direction; any grabbing, wrapping, "
    "pushing, or pulling; whether each participant is playing the ball or object or the "
    "opponent; head/eye direction; and how contact affects balance, path, reach, catch, shot, "
    "or movement. Include multiple or continuing contacts.\n"
    "- Outcome: the final visible result, including whether participants or the ball are in "
    "bounds, out of bounds, across a line, down, or still in play.\n\n"
    "If the play is shown from multiple angles or in replay, give one consistent account from "
    "the clearest views, state when the view changes, and flag uncertain identities instead of "
    "swapping who did what. Do not replace visible facts with generic labels like contested "
    "catch or competing for the ball. Report only visible facts; do not discuss rules, "
    "penalties, flags, officiating, or judgments."
)
CLIP_OBSERVER_QUESTION = "Describe the play and its environment in chronological detail."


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
