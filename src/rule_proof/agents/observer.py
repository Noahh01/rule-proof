from pathlib import Path

from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipFacts
from rule_proof.agents.runtime import coerce_model
from rule_proof.services.video_processor import image_data_url

OBSERVER_SYSTEM_PROMPT = (
    "Describe only what visibly happens in the clip, in chronological order, in at most "
    "70 words. Cover: what each relevant player does and in what direction; who "
    "initiates any contact and who receives it; what body part is used and where it "
    "lands (head/neck/helmet, chest, arm, legs); whether a player is defenseless or in "
    "the air; the ball's status and timing versus contact (before/after, caught, "
    "incomplete, loose); whether the defender is playing the ball; and what the camera "
    "obscures. Use only visible facts; do not mention rules or penalties."
)
OBSERVER_QUESTION = "Describe exactly what visibly happens in this clip."


def build_observer_message(frames: list[Path], *, fps: float) -> Message:
    """Build a user message with timestamped frame images.

    Args:
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.

    Returns:
        Agno user message containing timestamp labels and image parts.
    """
    content: list[dict[str, object]] = []
    for index, frame_path in enumerate(frames):
        content.append({"type": "text", "text": f"[{index / fps:.1f}s]"})
        content.append({"type": "image_url", "image_url": {"url": image_data_url(frame_path)}})
    content.append({"type": "text", "text": OBSERVER_QUESTION})
    return Message(role="user", content=content)


def build_observer_agent(model: OpenAIChat) -> Agent:
    """Build the Agno clip observer agent.

    Args:
        model: Agno chat model used for observation.

    Returns:
        Configured Agno agent with structured clip-facts output.
    """
    return Agent(
        name="clip_observer",
        model=model,
        instructions=[OBSERVER_SYSTEM_PROMPT],
        output_schema=ClipFacts,
        telemetry=False,
    )


def run_observer(agent: Agent, frames: list[Path], *, fps: float) -> ClipFacts:
    """Run the clip observer agent over timestamped frames.

    Args:
        agent: Agno clip observer agent.
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.

    Returns:
        Structured visible clip facts.

    Raises:
        ValueError: If no frames are provided or fps is invalid.
        RuntimeError: If the agent returns empty or invalid facts.
    """
    if not frames:
        raise ValueError("No frames supplied")
    if fps <= 0:
        raise ValueError("fps must be positive")
    response = agent.run(input=build_observer_message(frames, fps=fps))
    observed = coerce_model(response.content, ClipFacts, "clip facts")
    if not observed.facts.strip():
        raise RuntimeError("LLM returned empty clip facts")
    return observed
