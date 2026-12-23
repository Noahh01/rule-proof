from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipVerdict
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit

CLIP_VERDICT_PROMPT = (
    "Use only CLIP FACTS and RULEBOOK CONTEXT; do not invent facts or use outside "
    "knowledge of teams, players, games, or historical plays. Decide whether the action "
    "should be a penalty using the rule elements and the USER QUESTION. Do not assume "
    "the foul named in the question applies. Contact alone is not a penalty; normal "
    "hand-fighting, jockeying, or mutual contact is not a penalty. Use Penalty when the "
    "facts clearly establish all required rule elements and no exception or permissible "
    "act applies. Use No penalty when the facts clearly negate a required element or "
    "clearly establish an exception or permissible act. Use Insufficient evidence when "
    "a decisive fact needed to evaluate an element or exception is missing or unclear; "
    "do not resolve missing facts by assuming either a foul or an exception. verdict: "
    "Penalty, No penalty, or Insufficient evidence. reason: concise, stating "
    "the rule's required element(s) and the visible clip fact(s) that meet or fail "
    "them, citing the supporting page with the real filename from context metadata, "
    "e.g. [2026-NFL-Rulebook-Text.pdf p. 33]; if Insufficient evidence, name the "
    "missing decisive fact. Player ID is secondary: use team + role + number when "
    "readable; otherwise use a simple descriptor and never guess or stall on names. No "
    "timestamps or filler."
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


def build_clip_verdict_prompt(facts: str, question: str, hits: list[SearchHit]) -> str:
    """Build the verdict agent prompt from clip facts, question, and rule hits.

    Args:
        facts: Observed clip facts.
        question: User's question about the clip.
        hits: Retrieved rulebook chunks.

    Returns:
        Prompt containing the clip facts, retrieved rulebook context, and question.

    Raises:
        ValueError: If no rulebook context chunks are provided.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    return (
        f"CLIP FACTS:\n{facts}\n\n"
        f"RULEBOOK CONTEXT:\n\n{format_context(hits)}\n\n"
        f"USER QUESTION:\n{question}"
    )
