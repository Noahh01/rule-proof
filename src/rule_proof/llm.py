from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypedDict

from openai import OpenAI

from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import Settings
from rule_proof.video import video_data_url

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
CLIP_REVIEW_SYSTEM_PROMPT = (
    "You are reviewing a short video clip against a rulebook. Use the video for what "
    "is visible, including actions, players, and the sequence of events, and use the "
    "provided rulebook context for rules, definitions, and penalties. Cite the source "
    "file and page for every rulebook-based claim using the format [source_file p. N] "
    "or [source_file pp. N-M], only cite pages that support the claim, and do not "
    "include chunk IDs in citations. Prefer the rulebook's own wording for rule "
    "names, penalties, and definitions. Answer the question directly and concisely. "
    "If the video or context does not establish the answer, say what is missing "
    "instead of guessing."
)
VIDEO_TEMPERATURE = 0.6
VIDEO_TOP_P = 0.95


class TextContentPart(TypedDict):
    """A text content part in a chat message."""

    type: str
    text: str


class VideoUrl(TypedDict):
    """A video URL or data URL in a chat message."""

    url: str


class VideoContentPart(TypedDict):
    """A video content part in a chat message."""

    type: str
    video_url: VideoUrl


type ContentPart = TextContentPart | VideoContentPart


class ChatMessage(TypedDict):
    """A chat message with text or multimodal content."""

    role: str
    content: str | list[ContentPart]


def _page_range(hit: SearchHit) -> str:
    if hit.page_start == hit.page_end:
        return f"p. {hit.page_start}"
    return f"pp. {hit.page_start}-{hit.page_end}"


def format_context(hits: list[SearchHit]) -> str:
    """Format retrieved chunks into labeled rulebook context.

    Args:
        hits: Retrieved context chunks.

    Returns:
        Context chunks separated by blank lines with source and page labels.
    """
    return "\n\n".join(
        f"[{hit.source_file} {_page_range(hit)} | {hit.chunk_id}]\n{hit.text}" for hit in hits
    )


def build_messages(question: str, hits: list[SearchHit]) -> list[ChatMessage]:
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


def build_video_messages(
    question: str,
    video_url: str,
    hits: list[SearchHit],
    *,
    system_prompt: str = CLIP_REVIEW_SYSTEM_PROMPT,
) -> list[ChatMessage]:
    """Build chat messages containing a video, rulebook context, and question.

    Args:
        question: User question about the video.
        video_url: Video URL or base64 data URL.
        hits: Retrieved rulebook context chunks.
        system_prompt: System instruction for clip review.

    Returns:
        System and user messages in OpenAI chat format.
    """
    user_prompt = f"Rulebook context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "video_url", "video_url": {"url": video_url}},
            ],
        },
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

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """Request one chat completion and return the assistant text.

        Args:
            messages: Chat messages in OpenAI format.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling probability.

        Returns:
            Assistant response text.

        Raises:
            RuntimeError: If the response contains no text.
        """
        options: dict[str, float] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if top_p is not None:
            options["top_p"] = top_p
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **options,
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


def answer_video_question(
    question: str,
    hits: list[SearchHit],
    video_path: Path,
    llm: LLM | None = None,
    *,
    system_prompt: str = CLIP_REVIEW_SYSTEM_PROMPT,
) -> str:
    """Answer a question about a local video using rulebook context and an LLM.

    Args:
        question: User question about the video.
        hits: Retrieved rulebook context chunks.
        video_path: Local video path.
        llm: Optional preloaded LLM client.
        system_prompt: System instruction for clip review.

    Returns:
        LLM answer text.

    Raises:
        ValueError: If no context chunks are provided.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    client = llm or LLM.load()
    messages = build_video_messages(
        question,
        video_data_url(video_path),
        hits,
        system_prompt=system_prompt,
    )
    return client.complete(
        messages,
        temperature=VIDEO_TEMPERATURE,
        top_p=VIDEO_TOP_P,
    )
