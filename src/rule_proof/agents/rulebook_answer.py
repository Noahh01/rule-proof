from functools import lru_cache

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import Field, SecretStr

from rule_proof.agents.models import AgentModelConfig
from rule_proof.agents.runtime import build_chat_model
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import Settings


class RulebookAnswerModelConfig(AgentModelConfig):
    """Model configuration for the rulebook answer agent."""

    temperature: float = 0.5
    extra_body: dict[str, str | float | int] = Field(
        default_factory=lambda: {"reasoning_effort": "low"}
    )


RULEBOOK_ANSWER_PROMPT = (
    "You are a rulebook assistant. Answer the user's question directly using only "
    "the provided rulebook context. Start with the most relevant rule or definition, then "
    "add only the supporting details needed to answer, and ignore loosely related "
    "context. For foul questions, prioritize the rule defining the foul and its "
    "penalty over general equipment or procedure text. Cite the source file and "
    "page for every claim using the format [source_file p. N] or "
    "[source_file pp. N-M], only cite pages that support the claim, and do not "
    "include chunk IDs in citations. Prefer the "
    "rulebook's own wording for rule names, penalties, and definitions. Keep the "
    "answer concise and well-organized. If the context does not establish the "
    "answer, say what is missing instead of guessing."
)


def build_rulebook_answer_agent(model: OpenAIChat) -> Agent:
    """Build the Agno rulebook question-answering agent.

    Args:
        model: Agno chat model used for answering.

    Returns:
        Configured Agno agent.
    """
    return Agent(
        name="rulebook_answer",
        model=model,
        instructions=[RULEBOOK_ANSWER_PROMPT],
        telemetry=False,
    )


@lru_cache(maxsize=8)
def _cached_rulebook_answer_agent(model: str, api_key: str, base_url: str) -> Agent:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr(api_key),
        llm_base_url=base_url,
        llm_model=model,
    )
    return build_rulebook_answer_agent(
        build_chat_model(RulebookAnswerModelConfig(model=model), settings)
    )


def answer_rulebook_question(
    question: str,
    hits: list[SearchHit],
    *,
    settings: Settings | None = None,
) -> str:
    """Answer a question using retrieved rulebook chunks and an Agno agent.

    Args:
        question: User question.
        hits: Retrieved context chunks.
        settings: Optional runtime settings; defaults to environment config.

    Returns:
        Rulebook-grounded answer text.

    Raises:
        ValueError: If no context chunks are provided or settings are incomplete.
        RuntimeError: If the agent returns an empty response.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    config = settings or Settings()
    api_key = config.llm_api_key.get_secret_value() if config.llm_api_key is not None else ""
    agent = _cached_rulebook_answer_agent(config.llm_model or "", api_key, config.llm_base_url)
    user_prompt = f"Rulebook context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    response = agent.run(input=user_prompt)
    content = response.content
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("LLM returned an empty response")
    return content
