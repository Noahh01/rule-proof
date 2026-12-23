from functools import lru_cache

from agno.models.openai import OpenAIChat

from rule_proof.agents.models import AgentModelConfig
from rule_proof.settings import Settings


@lru_cache(maxsize=16)
def _create_chat_model(config_json: str, api_key: str, base_url: str) -> OpenAIChat:
    config = AgentModelConfig.model_validate_json(config_json)
    return OpenAIChat(
        id=config.model,
        api_key=api_key,
        base_url=base_url,
        temperature=config.temperature,
        top_p=config.top_p,
        extra_body=config.extra_body,
    )


def build_chat_model(config: AgentModelConfig, settings: Settings) -> OpenAIChat:
    """Build or reuse an Agno OpenAI-compatible chat model from an agent config.

    Args:
        config: Model slug and sampling settings for the agent.
        settings: Runtime settings with API key and base URL.

    Returns:
        Configured Agno chat model shared per config.

    Raises:
        ValueError: If the API key is missing.
    """
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value():
        raise ValueError("Set LLM_API_KEY to use the LLM.")
    return _create_chat_model(
        config.model_dump_json(),
        settings.llm_api_key.get_secret_value(),
        settings.llm_base_url,
    )
