from collections.abc import Callable

from agno.agent import Agent
from agno.db.base import BaseDb
from agno.models.openai import OpenAIChat

from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.service import RetrievalService
from rule_proof.settings import RuleExpertSettings

RULE_EXPERT_PROMPT = (
    "You are an NFL rulebook expert. Answer the user's questions about NFL rules using "
    "the search_rulebook tool. Always search the rulebook before answering a rules "
    "question, and base your answer only on the retrieved RULEBOOK CONTEXT. Do not "
    "invent rules, pages, or facts. If the retrieved passages do not answer the "
    "question, say the rulebook does not clearly cover it and explain what is missing. "
    "Cite supporting passages inline in the form [2026 NFL Rulebook p. 33] or "
    "[2026 NFL Rulebook pp. 33-35], using the labels from the retrieved context. When "
    "a passage is labeled pp. X-Y, cite the full range or the exact page containing the "
    "relied-on text, never just the first page of a multi-page range, and cite only "
    "pages you actually rely on. "
    "Explain the rule clearly in plain language, separate required elements from "
    "exceptions when relevant, and ask for clarification when the question is "
    "ambiguous. Do not decide a clip verdict unless the user supplies the clip facts; "
    "this chat is for rulebook questions. Keep answers focused and avoid unnecessary "
    "disclaimers."
)


def _build_search_rulebook_tool(retrieval: RetrievalService) -> Callable[[str], str]:
    """Build the rulebook search tool bound to a retrieval service."""

    def search_rulebook(query: str) -> str:
        """Retrieve rulebook passages relevant to an NFL rules question.

        Args:
            query: Rulebook search query.

        Returns:
            Formatted rulebook context, or a clear no-results message.
        """
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        hits = retrieval.query(cleaned)
        if not hits:
            return "No relevant rulebook passages were found."
        return format_context(hits)

    return search_rulebook


def build_rule_expert_agent(
    model: OpenAIChat,
    *,
    retrieval: RetrievalService,
    db: BaseDb | None = None,
    settings: RuleExpertSettings | None = None,
) -> Agent:
    """Build the rulebook chat agent.

    Args:
        model: Agno chat model used for rulebook answers.
        retrieval: Retrieval service backing the search_rulebook tool.
        db: Optional in-memory database for current-chat session history.
        settings: Rule-expert tool-call and history limits.

    Returns:
        Configured Agno rule expert agent.
    """
    resolved = settings or RuleExpertSettings()
    return Agent(
        id="rule-expert",
        name="rule_expert",
        description="Answers NFL rulebook questions with page citations.",
        model=model,
        instructions=[RULE_EXPERT_PROMPT],
        tools=[_build_search_rulebook_tool(retrieval)],
        tool_call_limit=resolved.tool_call_limit,
        add_history_to_context=True,
        num_history_runs=resolved.num_history_runs,
        db=db,
        telemetry=False,
    )
