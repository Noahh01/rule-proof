from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipVerdict
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit

CLIP_VERDICT_PROMPT = (
    "Use only CLIP FACTS and RULEBOOK CONTEXT; do not invent facts or rely on outside "
    "knowledge of teams, players, games, or historical plays. Answer the USER QUESTION "
    "under NFL rules, without assuming the outcome it suggests. Physical contact alone is "
    "not a violation; it must meet the rule's elements and any applicable exception.\n\n"
    "Choose the verdict label that directly answers the question:\n"
    "- Foul or penalty: Penalty or No penalty.\n"
    "- Scoring: Touchdown or No touchdown.\n"
    "- Catch: Catch or Incomplete pass.\n"
    "- Fumble: Fumble or No fumble.\n"
    "- First down: First down or No first down.\n"
    "Use the affirmative label when the facts clearly establish all required elements and "
    "no exception or permissible act is clearly established. Use the negative label when "
    "the facts clearly negate a required element or clearly establish an exception or "
    "permissible act. Use Insufficient evidence only when a required element itself is "
    "genuinely missing or unclear, not merely because an exception or permissible act is "
    "unproven. Do not resolve missing required elements by assuming either outcome, and do "
    "not turn an unproven exception into Insufficient evidence when the required elements "
    "are otherwise clearly met.\n\n"
    "reason: Begin with the verdict label followed by a colon, then one clear paragraph in "
    "direct prose. Lead with the ruling, then state the rule's required element(s) and the "
    "visible clip fact(s) that meet, fail, or leave them unclear, citing the supporting "
    "page(s) from RULEBOOK CONTEXT as [2026 NFL Rulebook p. 33] or "
    "[2026 NFL Rulebook pp. 33-35]. Copy the page label from RULEBOOK CONTEXT: for a "
    "passage labeled pp. X-Y, cite the full range or the exact page relied on, never just "
    "the first page, and cite only pages you rely on. For penalty questions, name the "
    "specific penalty and yardage when supported. For Insufficient evidence, name the "
    "missing required-element fact. Refer to participants by team, role, and number from "
    'CLIP FACTS when available (e.g., "Saints receiver #11"), never guessing or '
    "inventing names. Use timestamps only when they clarify a specific moment. Avoid "
    "repetition and filler."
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
        expected_output=(
            "A verdict label and a concise reason that begins with that label and supports "
            "it using only the observed clip facts and cited rulebook context."
        ),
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
