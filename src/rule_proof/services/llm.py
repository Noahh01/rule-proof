from agno.models.openrouter import OpenRouter

from rule_proof.settings import AgentModelSettings, LLMSettings, ReasoningMode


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
        self._models: dict[tuple[str, float, ReasoningMode, float], OpenRouter] = {}

    def build(
        self,
        model: str,
        *,
        temperature: float,
        timeout_seconds: float,
        reasoning: ReasoningMode = "default",
    ) -> OpenRouter:
        """Return a cached Agno chat model for a model slug.

        Args:
            model: Model slug to request.
            temperature: Sampling temperature.
            timeout_seconds: Per-request timeout in seconds.
            reasoning: Optional OpenRouter reasoning mode override.

        Returns:
            Configured Agno chat model shared per model, settings, and reasoning.
        """
        resolved_model = model.strip()
        key = (resolved_model, temperature, reasoning, timeout_seconds)
        cached = self._models.get(key)
        if cached is None:
            cached = OpenRouter(
                id=resolved_model,
                api_key=self._api_key,
                temperature=temperature,
                timeout=timeout_seconds,
                extra_body=_reasoning_extra_body(reasoning),
                max_retries=self._settings.max_retries,
            )
            self._models[key] = cached
        return cached

    def build_for(self, agent: AgentModelSettings) -> OpenRouter:
        """Return a cached model for one configured agent.

        Args:
            agent: Agent model settings.

        Returns:
            Configured Agno chat model.
        """
        return self.build(
            agent.model,
            temperature=agent.temperature,
            timeout_seconds=agent.timeout_seconds,
            reasoning=agent.reasoning,
        )
