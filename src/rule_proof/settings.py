from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`.

    Attributes:
        llm_api_key: API key for the OpenAI-compatible LLM endpoint.
        llm_model: Model slug used for chat completions.
        llm_base_url: Base URL of the OpenAI-compatible LLM endpoint.
        llm_query_model: Optional model override for the clip query planner.
        llm_verdict_model: Optional model override for the clip verdict agent.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_query_model: str | None = None
    llm_verdict_model: str | None = None
