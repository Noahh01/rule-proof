from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.services.video_processor import SelectedFrame, image_data_url

CLIP_OBSERVER_PROMPT = (
    "You observe timestamped video frames sampled at irregular intervals. Write one "
    "chronological description in a single response that accounts for every supplied "
    "frame. Do not skip, merge, or invent frames, timestamps, replays, camera cuts, or "
    "time ranges, and do not assume adjacent frames are consecutive. Do not use outside "
    "knowledge of teams, players, games, or past plays; identify participants "
    "consistently by visible team, role, number, or appearance and never guess names. "
    "Describe the full visible action: participant movement, any ball or object "
    "activity, interactions, and the result. When physical contact or an interaction "
    "is visible, state who contacts whom, which body parts are involved, what each "
    "participant is doing with their hands, arms, and head, whether each is playing "
    "the ball or object, whether contact occurs before, as, or after the ball or "
    "object arrives, and the effect on movement. Note camera angle or occlusion when "
    "it affects visibility. If a decisive detail is unclear, say which detail is "
    "unclear rather than guessing. Report only visible actions and physical facts. Do "
    "not mention rules, penalties, flags, officiating, legality, or whether you are "
    "judging them."
)
CLIP_OBSERVER_QUESTION = "Describe what visibly happens in each timestamped frame."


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
