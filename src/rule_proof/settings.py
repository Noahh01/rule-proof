from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
MAX_WINDOW_SECONDS = 15.0
ReasoningMode = Literal["default", "off", "low", "medium", "high"]


class _EnvSettings(BaseSettings):
    """Base settings that load `.env` files."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


class LLMSettings(_EnvSettings):
    """OpenAI-compatible LLM endpoint configuration.

    Attributes:
        api_key: API key for the LLM endpoint.
        model: Default model slug used for chat completions.
        base_url: Base URL of the OpenAI-compatible endpoint.
        query_model: Optional model override for the clip query planner.
        verdict_model: Optional model override for the clip verdict agent.
        temperature: Default sampling temperature.
        query_temperature: Sampling temperature for the clip query planner.
        verdict_temperature: Sampling temperature for the clip verdict agent.
        verdict_reasoning: OpenRouter reasoning mode for the clip verdict agent.
        top_p: Nucleus sampling probability.
        timeout_seconds: Timeout in seconds for each LLM request.
        retries: Number of Agno retries after retryable model provider errors.
        delay_between_retries: Base delay in seconds between retries.
        exponential_backoff: Whether retry delays double each attempt.
    """

    model_config = SettingsConfigDict(env_prefix="LLM_")

    api_key: SecretStr | None = None
    model: str | None = None
    base_url: str = DEFAULT_LLM_BASE_URL
    query_model: str | None = None
    verdict_model: str | None = None
    temperature: float = Field(default=0.2, ge=0)
    query_temperature: float = Field(default=0.3, ge=0)
    verdict_temperature: float = Field(default=0.2, ge=0)
    verdict_reasoning: ReasoningMode = "medium"
    top_p: float = Field(default=0.95, gt=0, le=1)
    timeout_seconds: float = Field(default=120.0, gt=0)
    retries: int = Field(default=2, ge=0)
    delay_between_retries: float = Field(default=1.0, ge=0)
    exponential_backoff: bool = True

    def require_api_key(self) -> str:
        """Return the configured API key.

        Returns:
            Secret API key value.

        Raises:
            ValueError: If the API key is missing or empty.
        """
        if self.api_key is None or not self.api_key.get_secret_value():
            raise ValueError("Set LLM_API_KEY to use the LLM.")
        return self.api_key.get_secret_value()

    def require_model(self) -> str:
        """Return the configured default model slug.

        Returns:
            Model slug.

        Raises:
            ValueError: If the model is missing or empty.
        """
        model = (self.model or "").strip()
        if not model:
            raise ValueError("Set LLM_MODEL to use the LLM.")
        return model


class RetrievalSettings(_EnvSettings):
    """Local retrieval and LanceDB configuration.

    Attributes:
        db_path: Local LanceDB directory.
        limit: Number of ranked chunks to keep.
        candidate_limit: Hybrid-search candidates per query.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
        embedding_model: Sentence-transformer model ID for embeddings.
        reranker_model: Cross-encoder model ID for reranking.
    """

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_")

    db_path: Path = Field(default=Path("data/lancedb"))
    limit: int = Field(default=5, gt=0)
    candidate_limit: int = Field(default=20, gt=0)
    neighbor_hits: int = Field(default=2, ge=0)
    embedding_model: str = "microsoft/harrier-oss-v1-0.6b"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"


class VideoSettings(_EnvSettings):
    """Video frame extraction configuration.

    Attributes:
        max_window_seconds: Maximum selected clip window duration to process.
        analysis_fps: Target analysis FPS cap; lower-FPS sources use native FPS.
        selection_fps: Steady frame sampling rate across the selected window.
        observer_image_max_width: Maximum width in pixels for observer images.
    """

    model_config = SettingsConfigDict(env_prefix="VIDEO_")

    max_window_seconds: float = Field(
        default=MAX_WINDOW_SECONDS,
        gt=0,
        le=MAX_WINDOW_SECONDS,
    )
    analysis_fps: float = Field(default=30.0, gt=0)
    selection_fps: float = Field(default=10.0, gt=0)
    observer_image_max_width: int = Field(default=768, gt=0)


class IngestSettings(_EnvSettings):
    """PDF ingestion configuration.

    Attributes:
        chunk_size: Maximum number of tokens per chunk.
        pdf_path: Default rulebook PDF ingested when the local store is missing.
        title: Document title stored with the ingested rulebook.
    """

    model_config = SettingsConfigDict(env_prefix="INGEST_")

    chunk_size: int = Field(default=512, gt=0)
    pdf_path: Path = Field(default=Path("data/rulebooks/2026-NFL-Rulebook-Text.pdf"))
    title: str = "2026 NFL Rulebook"


class EvalSettings(_EnvSettings):
    """Retrieval evaluation configuration.

    Attributes:
        path: YAML path for the labeled evaluation dataset.
        bootstrap_resamples: Number of bootstrap resamples for the nDCG CI.
        bootstrap_seed: Seed for deterministic bootstrap resampling.
    """

    model_config = SettingsConfigDict(env_prefix="EVAL_")

    path: Path = Field(default=Path("evals/nfl_rulebook.yaml"))
    bootstrap_resamples: int = Field(default=1000, gt=0)
    bootstrap_seed: int = 0


class AgentOSSettings(_EnvSettings):
    """AgentOS API connection and server configuration.

    Attributes:
        timeout_seconds: Maximum seconds to wait for a workflow run.
        host: Host interface for the local AgentOS server.
        port: Port for the local AgentOS server.
    """

    model_config = SettingsConfigDict(env_prefix="AGENTOS_")

    timeout_seconds: float = Field(default=180.0, gt=0)
    host: str = "127.0.0.1"
    port: int = Field(default=7777, gt=0, le=65535)

    @property
    def base_url(self) -> str:
        """Return the base URL used to call the AgentOS API."""
        return f"http://{self.host}:{self.port}"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`.

    Attributes:
        llm: LLM endpoint and model settings.
        retrieval: Retrieval and local store settings.
        video: Video frame extraction settings.
        ingest: PDF ingestion settings.
        eval: Retrieval evaluation settings.
        agentos: AgentOS API connection settings.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    agentos: AgentOSSettings = Field(default_factory=AgentOSSettings)
