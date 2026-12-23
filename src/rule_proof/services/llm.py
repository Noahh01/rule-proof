from agno.models.openai import OpenAIChat

from rule_proof.settings import LLMSettings


class ChatModelService:
    """Builds and caches Agno chat models from LLM settings."""

    def __init__(self, settings: LLMSettings) -> None:
        """Initialize the model service.

        Args:
            settings: LLM endpoint and sampling settings.
        """
        self._settings = settings
        self._api_key = settings.require_api_key()
        self._models: dict[tuple[str, float], OpenAIChat] = {}

    def build(self, model: str, *, temperature: float | None = None) -> OpenAIChat:
        """Return a cached Agno chat model for a model slug.

        Args:
            model: Model slug to request.
            temperature: Optional sampling temperature override.

        Returns:
            Configured Agno chat model shared per model and temperature.
        """
        resolved_temperature = self._settings.temperature if temperature is None else temperature
        key = (model, resolved_temperature)
        cached = self._models.get(key)
        if cached is None:
            cached = OpenAIChat(
                id=model,
                api_key=self._api_key,
                base_url=self._settings.base_url,
                temperature=resolved_temperature,
                top_p=self._settings.top_p,
                extra_body=self._settings.extra_body,
            )
            self._models[key] = cached
        return cached
