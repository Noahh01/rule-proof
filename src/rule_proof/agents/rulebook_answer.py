from agno.agent import Agent
from agno.models.openai import OpenAIChat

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
