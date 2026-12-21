from dataclasses import dataclass
from typing import Self

from openai import OpenAI

from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import Settings

SYSTEM_PROMPT = (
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


def _page_range(hit: SearchHit) -> str:
    if hit.page_start == hit.page_end:
        return f"p. {hit.page_start}"
    return f"pp. {hit.page_start}-{hit.page_end}"


def format_context(hits: list[SearchHit]) -> str:
    """Format retrieved chunks into labeled rulebook context.

    Args:
        hits: Retrieved context chunks.

    Returns:
        Excerpts separated by blank lines with source and page labels.
    """
    return "\n\n".join(
        f"[{hit.source_file} {_page_range(hit)} | {hit.chunk_id}]\n{hit.text}" for hit in hits
    )


def build_messages(question: str, hits: list[SearchHit]) -> list[dict[str, str]]:
    """Build chat messages for a rulebook-grounded question.

    Args:
        question: User question.
        hits: Retrieved context chunks.

    Returns:
        System and user messages in OpenAI chat format.
    """
    user_prompt = f"Rulebook context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


@dataclass(frozen=True, slots=True)
class LLM:
    """Thin wrapper around an OpenAI-compatible chat completions client.

    Attributes:
        client: OpenAI-compatible API client.
        model: Model slug to request.
    """

    client: OpenAI
    model: str

    @classmethod
    def load(cls, settings: Settings | None = None) -> Self:
        """Load an LLM client from environment settings.

        Args:
            settings: Optional preloaded settings; defaults to environment config.

        Returns:
            Configured LLM client.

        Raises:
            ValueError: If the API key or model is missing.
        """
        config = settings or Settings()
        if config.llm_api_key is None or not config.llm_api_key.get_secret_value():
            raise ValueError("Set LLM_API_KEY to use the LLM.")
        if not config.llm_model:
            raise ValueError("Set LLM_MODEL to use the LLM.")
        client = OpenAI(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key.get_secret_value(),
        )
        return cls(client=client, model=config.llm_model)

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Request one chat completion and return the assistant text.

        Args:
            messages: Chat messages in OpenAI format.

        Returns:
            Assistant response text.

        Raises:
            RuntimeError: If the response contains no text.
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        if not response.choices:
            raise RuntimeError("LLM returned no choices")
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM returned an empty response")
        return content


def answer_question(
    question: str,
    hits: list[SearchHit],
    llm: LLM | None = None,
) -> str:
    """Answer a question using retrieved rulebook chunks and an LLM.

    Args:
        question: User question.
        hits: Retrieved context chunks.
        llm: Optional preloaded LLM client.

    Returns:
        LLM answer text.

    Raises:
        ValueError: If no context chunks are provided.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    client = llm or LLM.load()
    return client.complete(build_messages(question, hits))
