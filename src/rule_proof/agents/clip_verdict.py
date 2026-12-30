from agno.agent import Agent
from agno.models.openai import OpenAIChat

from rule_proof.agents.models import ClipVerdict
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit

CLIP_VERDICT_PROMPT = (
    "Use only CLIP FACTS and RULEBOOK CONTEXT; do not invent facts or use outside "
    "knowledge of teams, players, games, or historical plays. Answer the USER QUESTION "
    "under NFL rules using the rule elements. Do not assume the outcome suggested by "
    "the question applies. Physical contact alone is not a violation; it must meet the "
    "rule's elements and any applicable exception.\n\n"
    "Choose the verdict label that directly answers the question:\n"
    "- Foul or penalty questions: Penalty or No penalty.\n"
    "- Scoring questions: Touchdown or No touchdown.\n"
    "- Catch questions: Catch or Incomplete pass.\n"
    "- Fumble questions: Fumble or No fumble.\n"
    "- First-down questions: First down or No first down.\n"
    "Use the affirmative label when the facts clearly establish all required rule "
    "elements and no exception or permissible act is clearly established. Use the "
    "negative label when the facts clearly negate a required element or clearly "
    "establish an exception or permissible act. Use Insufficient evidence only when a "
    "required element itself is genuinely missing or unclear, not merely because an "
    "exception or permissible act is unproven. Do not resolve missing required "
    "elements by assuming either outcome, and do not turn an unproven exception into "
    "Insufficient evidence when the required elements are otherwise clearly met.\n\n"
    "reason: Begin with the verdict label followed by a colon. Write one clear paragraph "
    "in natural, direct prose. Lead with the ruling, then state the rule's required "
    "element(s) and the visible clip fact(s) that meet, fail, or leave them unclear, "
    "citing the supporting page(s) from RULEBOOK CONTEXT in the form "
    "[2026 NFL Rulebook p. 33] or [2026 NFL Rulebook pp. 33-35]. Copy the page label "
    "shown in RULEBOOK CONTEXT: when a passage is labeled pp. X-Y, cite the full range "
    "or the exact page containing the relied-on text, never just the first page of a "
    "multi-page range, and cite only pages you actually rely on. For penalty questions, "
    "name the specific penalty and yardage when supported by RULEBOOK CONTEXT. If "
    "Insufficient evidence, name the missing required-element fact. Refer to "
    "participants using the team, role, and number given in CLIP FACTS whenever "
    'available (for example, "Saints receiver #11" or "Rams defender #23"); otherwise '
    "use a clear descriptor and never guess or invent names. Use timestamps only when "
    "they clarify a specific moment. Avoid repetition and filler."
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
