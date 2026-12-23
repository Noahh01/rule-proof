from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import Field

from rule_proof.agents.models import AgentModelConfig, ClipVerdict
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit


class VerdictModelConfig(AgentModelConfig):
    """Model configuration for the clip verdict agent."""

    temperature: float = 0.6
    extra_body: dict[str, str | float | int] = Field(
        default_factory=lambda: {"reasoning_effort": "low"}
    )


CLIP_VERDICT_PROMPT = (
    "Use CLIP FACTS as the observed action; do not invent additional facts. Decide "
    "whether the action should be a penalty using RULEBOOK CONTEXT and USER QUESTION. "
    "Do not assume the foul named in the question applies. Contact alone is not a "
    "penalty; normal hand-fighting, jockeying, or mutual contact is not a penalty. "
    "Default to No penalty unless the facts clearly meet a rule's elements; use "
    "Insufficient evidence if the facts or rule context are too unclear. verdict: "
    "Penalty, No penalty, or Insufficient evidence. reason: concise, proving the verdict "
    "by stating the rule's required element(s) and the visible clip fact(s) "
    "that meet or fail them, citing the supporting page with the real filename from "
    "the context metadata, e.g. [2026-NFL-Rulebook-Text.pdf p. 33]. Player ID is "
    "secondary: use team + role + number when readable; otherwise use a simple "
    "descriptor and never guess or stall on names. No timestamps or filler."
)


def build_clip_verdict_agent(model: OpenAIChat) -> Agent:
    """Build the Agno clip verdict agent.

    Args:
        model: Agno chat model used for verdict decisions.

    Returns:
        Configured Agno agent with structured verdict output.
    """
    return Agent(
        name="clip_verdict",
        model=model,
        instructions=[CLIP_VERDICT_PROMPT],
        output_schema=ClipVerdict,
        telemetry=False,
    )


def run_clip_verdict(
    agent: Agent,
    facts: str,
    question: str,
    hits: list[SearchHit],
) -> ClipVerdict:
    """Run the verdict agent from clip facts, retrieved rules, and the question.

    Args:
        agent: Agno verdict agent.
        facts: Observed clip facts.
        question: User's question about the clip.
        hits: Retrieved rulebook chunks.

    Returns:
        Structured penalty verdict and supporting reason.

    Raises:
        ValueError: If no rulebook context chunks are provided.
        RuntimeError: If the agent returns invalid output.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    user_prompt = (
        f"CLIP FACTS:\n{facts}\n\n"
        f"RULEBOOK CONTEXT:\n\n{format_context(hits)}\n\n"
        f"USER QUESTION:\n{question}"
    )
    response = agent.run(input=user_prompt)
    verdict = response.content
    if not isinstance(verdict, ClipVerdict):
        raise RuntimeError("LLM returned invalid clip verdict")
    return verdict
