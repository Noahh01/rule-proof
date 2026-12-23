from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipVerdict
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit

CLIP_VERDICT_PROMPT = (
    "Use CLIP FACTS as the observed action; do not invent additional facts. Decide "
    "whether the action should be a penalty using RULEBOOK CONTEXT and USER QUESTION. "
    "Do not assume the foul named in the question applies. Contact alone is not a "
    "penalty; normal hand-fighting, jockeying, or mutual contact is not a penalty. If "
    "the facts or rule context are too unclear to evaluate an element, use Insufficient "
    "evidence. Otherwise default to No penalty unless the facts clearly meet a rule's "
    "elements. verdict: Penalty, No penalty, or Insufficient evidence. reason: concise, "
    "proving the verdict by stating the rule's required element(s) and the visible clip "
    "fact(s) that meet or fail them, citing the supporting page with the real filename "
    "from the context metadata, e.g. [2026-NFL-Rulebook-Text.pdf p. 33]. Player ID is "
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
