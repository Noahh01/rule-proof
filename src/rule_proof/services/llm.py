from agno.models.openrouter import OpenRouter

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
        self._models: dict[tuple[str, float, ReasoningMode], OpenRouter] = {}

    def build(
        self,
        model: str,
        *,
        temperature: float,
        reasoning: ReasoningMode = "default",
    ) -> OpenRouter:
        """Return a cached Agno chat model for a model slug.

        Args:
            model: Model slug to request.
            temperature: Sampling temperature.
            reasoning: Optional OpenRouter reasoning mode override.

        Returns:
            Configured Agno chat model shared per model, temperature, and reasoning.
        """
        resolved_model = model.strip()
        key = (resolved_model, temperature, reasoning)
        cached = self._models.get(key)
        if cached is None:
            cached = OpenRouter(
                id=resolved_model,
                api_key=self._api_key,
                temperature=temperature,
                timeout=self._settings.timeout_seconds,
                extra_body=_reasoning_extra_body(reasoning),
                retries=self._settings.retries,
                delay_between_retries=self._settings.delay_between_retries,
                exponential_backoff=self._settings.exponential_backoff,
            )
            self._models[key] = cached
        return cached
