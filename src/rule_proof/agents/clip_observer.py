from pathlib import Path

from agno.agent import Agent
from agno.models.message import Message
from agno.models.openai import OpenAIChat
from pydantic import Field

from rule_proof.agents.models import AgentModelConfig, ClipFacts
from rule_proof.services.video_processor import image_data_url


class ObserverModelConfig(AgentModelConfig):
    """Model configuration for the clip observer agent."""

    temperature: float = 0.5
    extra_body: dict[str, str | float | int] = Field(
        default_factory=lambda: {"reasoning_effort": "low"}
    )


CLIP_OBSERVER_PROMPT = (
    "Describe exactly what visibly happens in the scene, in chronological order and one "
    "paragraph: each participant's actions and movement, and any physical contact—who "
    "makes contact with whom, which body parts are involved, and how it happens "
    "relative to the play. If contact or an action is obscured, say it is unclear rather "
    "than saying it did not happen. Report only visible facts; no rules or penalties."
)
CLIP_OBSERVER_QUESTION = "Describe exactly what visibly happens in this clip."


def build_clip_observer_message(frames: list[Path], *, fps: float) -> Message:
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


def run_clip_observer(agent: Agent, frames: list[Path], *, fps: float) -> ClipFacts:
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
    response = agent.run(input=build_clip_observer_message(frames, fps=fps))
    observed = response.content
    if not isinstance(observed, ClipFacts):
        raise RuntimeError("LLM returned invalid clip facts")
    if not observed.facts.strip():
        raise RuntimeError("LLM returned empty clip facts")
    return observed
