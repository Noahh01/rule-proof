from agno.models.openai import OpenAIChat

from rule_proof.settings import LLMSettings, ReasoningMode


def _reasoning_extra_body(reasoning: ReasoningMode) -> dict[str, object] | None:
    """Translate a reasoning mode into OpenRouter's unified parameter."""
    if reasoning == "default":
        return None
    if reasoning == "off":
        return {"reasoning": {"enabled": False}}
    return {"reasoning": {"effort": reasoning}}


class ChatModelService:
    """Builds and caches Agno chat models from LLM settings."""

    def __init__(self, settings: LLMSettings) -> None:
        """Initialize the model service.

        Args:
            settings: LLM endpoint and sampling settings.
        """
        self._settings = settings
        self._api_key = settings.require_api_key()
        self._default_model = settings.require_model()
        self._models: dict[tuple[str, float, ReasoningMode], OpenAIChat] = {}

    def build(
        self,
        model: str,
        *,
        temperature: float | None = None,
        reasoning: ReasoningMode = "default",
    ) -> OpenAIChat:
        """Return a cached Agno chat model for a model slug.

        Args:
            model: Model slug to request.
            temperature: Optional sampling temperature override.
            reasoning: Optional OpenRouter reasoning mode override.

        Returns:
            Configured Agno chat model shared per model, temperature, and reasoning.
        """
        resolved_model = model or self._default_model
        resolved_temperature = self._settings.temperature if temperature is None else temperature
        key = (resolved_model, resolved_temperature, reasoning)
        cached = self._models.get(key)
        if cached is None:
            cached = OpenAIChat(
                id=resolved_model,
                api_key=self._api_key,
                base_url=self._settings.base_url,
                temperature=resolved_temperature,
                top_p=self._settings.top_p,
                timeout=self._settings.timeout_seconds,
                extra_body=_reasoning_extra_body(reasoning),
                retries=self._settings.retries,
                delay_between_retries=self._settings.delay_between_retries,
                exponential_backoff=self._settings.exponential_backoff,
            )
            self._models[key] = cached
        return cached
