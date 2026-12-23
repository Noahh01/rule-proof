from rule_proof.agents.rulebook_answer import build_rulebook_answer_agent
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit
from rule_proof.services.llm import ChatModelService
from rule_proof.settings import Settings


class RulebookAnswerService:
    """Answers rulebook questions with a settings-configured Agno agent."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the service and build its Agno agent.

        Args:
            settings: Application settings with LLM configuration.
        """
        models = ChatModelService(settings.llm)
        model = models.build(settings.llm.model or "")
        self._agent = build_rulebook_answer_agent(model)

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        """Answer a question using retrieved rulebook chunks.

        Args:
            question: User question.
            hits: Retrieved context chunks.

        Returns:
            Rulebook-grounded answer text.

        Raises:
            ValueError: If no context chunks are provided.
            RuntimeError: If the agent returns an empty response.
        """
        if not hits:
            raise ValueError("No context chunks supplied")
        user_prompt = f"Rulebook context:\n\n{format_context(hits)}\n\nQuestion: {question}"
        response = self._agent.run(input=user_prompt)
        content = response.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM returned an empty response")
        return content
