from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, TypedDict

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import Settings
from rule_proof.video import image_data_url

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
    "Decide if the visible action should be a penalty under the rulebook context. "
    "Frames are timestamped. Verify the user's claim; don't invent facts. Call a "
    "penalty when visible contact meets the rule even without a flag; use "
    "Insufficient evidence if contact or rule is unclear. verdict: Penalty, No "
    "penalty, or Insufficient evidence. reason: ≤60 words proving the verdict by "
    "stating the rule's required element(s) and the visible clip fact(s) that meet "
    "or fail them, citing the supporting page with the real filename from the context "
    "metadata, e.g. [2026-NFL-Rulebook-Text.pdf p. 33]. "
    "Player ID is secondary: use team + role + number when readable (e.g., Rams "
    "defender #23); otherwise use a simple descriptor (e.g., the defender or the "
    "receiver) and never guess or stall on names. Add a name in parentheses only if "
    "clear. Do not include timestamps in reason; describe the sequence only. No "
    "filler."
)
CLIP_VERDICT_RESPONSE_FORMAT: dict[str, object] = {
    "type": "json_schema",
    "json_schema": {
        "name": "clip_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["Penalty", "No penalty", "Insufficient evidence"],
                },
                "reason": {"type": "string"},
            },
            "required": ["verdict", "reason"],
            "additionalProperties": False,
        },
    },
}
CLIP_REVIEW_TEMPERATURE = 1.0
CLIP_REVIEW_TOP_P = 0.95
CLIP_REVIEW_EXTRA_BODY: dict[str, float | int] = {
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


class ClipVerdict(BaseModel):
    """Structured penalty verdict for a clip review."""

    verdict: Literal["Penalty", "No penalty", "Insufficient evidence"]
    reason: str


def _video_sampling_options(model: str) -> dict[str, object]:
    if "nemotron" in model:
        return {"temperature": 0.6, "top_p": 0.95}
    if "glm" in model:
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "extra_body": {"reasoning_effort": "low"},
        }
    return {
        "temperature": CLIP_REVIEW_TEMPERATURE,
        "top_p": CLIP_REVIEW_TOP_P,
        "extra_body": CLIP_REVIEW_EXTRA_BODY,
    }


class TextContentPart(TypedDict):
    """A text content part in a chat message."""

    type: str
    text: str


class ImageUrl(TypedDict):
    """An image URL or data URL in a chat message."""

    url: str


class ImageContentPart(TypedDict):
    """An image content part in a chat message."""

    type: str
    image_url: ImageUrl


type ContentPart = TextContentPart | ImageContentPart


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


def build_clip_messages(
    question: str,
    hits: list[SearchHit],
    frames: list[Path],
    *,
    fps: float,
    system_prompt: str = CLIP_REVIEW_SYSTEM_PROMPT,
) -> list[ChatMessage]:
    """Build chat messages containing timestamped frames, rulebook context, and question.

    Args:
        question: User question about the clip.
        hits: Retrieved rulebook context chunks.
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.
        system_prompt: System instruction for clip review.

    Returns:
        System and user messages in OpenAI chat format.
    """
    content: list[ContentPart] = []
    for index, frame_path in enumerate(frames):
        content.append({"type": "text", "text": f"[{index / fps:.1f}s]"})
        content.append({"type": "image_url", "image_url": {"url": image_data_url(frame_path)}})
    content.append(
        {
            "type": "text",
            "text": f"Rulebook context:\n\n{format_context(hits)}\n\nQuestion: {question}",
        }
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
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
        extra_body: dict[str, float | int] | None = None,
        response_format: dict[str, object] | None = None,
    ) -> str:
        """Request one chat completion and return the assistant text.

        Args:
            messages: Chat messages in OpenAI format.
            temperature: Optional sampling temperature.
            top_p: Optional nucleus sampling probability.
            extra_body: Optional provider-specific sampling parameters.
            response_format: Optional structured output response format.

        Returns:
            Assistant response text.

        Raises:
            RuntimeError: If the response contains no text.
        """
        options: dict[str, object] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if top_p is not None:
            options["top_p"] = top_p
        if extra_body is not None:
            options["extra_body"] = extra_body
        if response_format is not None:
            options["response_format"] = response_format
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
    frames: list[Path],
    *,
    fps: float,
    llm: LLM | None = None,
    system_prompt: str = CLIP_REVIEW_SYSTEM_PROMPT,
) -> ClipVerdict:
    """Answer a penalty question about a clip using timestamped frames and rulebook context.

    Args:
        question: User question about the clip.
        hits: Retrieved rulebook context chunks.
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.
        llm: Optional preloaded LLM client.
        system_prompt: System instruction for clip review.

    Returns:
        Structured clip verdict.

    Raises:
        ValueError: If no context chunks or frames are provided, or fps is invalid.
        RuntimeError: If the model returns an invalid clip verdict.
    """
    if not hits:
        raise ValueError("No context chunks supplied")
    if not frames:
        raise ValueError("No frames supplied")
    if fps <= 0:
        raise ValueError("fps must be positive")
    client = llm or LLM.load()
    messages = build_clip_messages(
        question,
        hits,
        frames,
        fps=fps,
        system_prompt=system_prompt,
    )
    content = client.complete(
        messages,
        response_format=CLIP_VERDICT_RESPONSE_FORMAT,
        **_video_sampling_options(client.model),
    )
    try:
        return ClipVerdict.model_validate_json(content)
    except ValidationError as exc:
        raise RuntimeError(f"LLM returned invalid clip verdict: {exc}") from exc
