from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
MAX_WINDOW_SECONDS = 15.0
ReasoningMode = Literal["default", "off", "low", "medium", "high"]


class _EnvSettings(BaseSettings):
    """Base settings that load `.env`, environment, and `config.yaml` values."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    yaml_section: ClassVar[str]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(
                settings_cls,
                yaml_file=CONFIG_PATH,
                yaml_config_section=cls.yaml_section,
            ),
            file_secret_settings,
        )


class AgentModelSettings(BaseModel):
    """OpenRouter model, sampling, and timeout settings for one agent.

    Attributes:
        model: Model slug to request.
        temperature: Sampling temperature.
        timeout_seconds: Timeout in seconds for each request.
        reasoning: OpenRouter reasoning mode; `default` sends no override.
    """

    model: str
    temperature: float = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    reasoning: ReasoningMode = "default"

    @field_validator("model")
    @classmethod
    def _require_model(cls, value: str) -> str:
        model = value.strip()
        if not model:
            raise ValueError("model must not be empty")
        return model


class RuleExpertSettings(_EnvSettings):
    """Rule-expert agent tool-call and conversation-history limits.

    Attributes:
        tool_call_limit: Maximum number of tool calls per run.
        num_history_runs: Number of prior chat runs included in context.
    """

    model_config = SettingsConfigDict(env_prefix="RULE_EXPERT_")
    yaml_section: ClassVar[str] = "rule_expert"

    tool_call_limit: int = Field(ge=0)
    num_history_runs: int = Field(ge=0)


class LLMSettings(_EnvSettings):
    """OpenRouter models and shared request configuration.

    Attributes:
        api_key: OpenRouter API key.
        max_retries: Number of retries for failed model requests.
        clip_observer: Model settings for the clip observer agent.
        clip_query_planner: Model settings for the rule-query planner agent.
        clip_verdict: Model settings for the clip verdict agent.
        rule_expert: Model settings for the rule-expert chat agent.
    """

    model_config = SettingsConfigDict(env_prefix="LLM_", env_nested_delimiter="__")
    yaml_section: ClassVar[str] = "llm"

    api_key: SecretStr | None = None
    max_retries: int = Field(default=0, ge=0)
    clip_observer: AgentModelSettings
    clip_query_planner: AgentModelSettings
    clip_verdict: AgentModelSettings
    rule_expert: AgentModelSettings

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


class RetrievalSettings(_EnvSettings):
    """Local retrieval and LanceDB configuration.

    Attributes:
        db_path: Local LanceDB directory.
        limit: Number of ranked chunks to keep.
        candidate_limit: Hybrid-search candidates per query.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
        embedding_model: Sentence-transformer model ID for embeddings.
        reranker_model: Cross-encoder model ID for reranking.
        embedding_batch_size: Batch size for embedding requests.
        reranker_batch_size: Batch size for reranker predictions.
    """

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_")
    yaml_section: ClassVar[str] = "retrieval"

    db_path: Path
    limit: int = Field(gt=0)
    candidate_limit: int = Field(gt=0)
    neighbor_hits: int = Field(ge=0)
    embedding_model: str
    reranker_model: str
    embedding_batch_size: int = Field(gt=0)
    reranker_batch_size: int = Field(gt=0)


class VideoSettings(_EnvSettings):
    """Video preprocessing configuration (frame extraction and sampling).

    Attributes:
        max_window_seconds: Maximum selected clip window duration to process.
        analysis_fps: Target analysis FPS cap; lower-FPS sources use native FPS.
        selection_fps: Steady frame sampling rate across the selected window.
        observer_image_max_width: Maximum width in pixels for observer images.
        evidence_image_max_width: Maximum width in pixels for returned evidence frames.
    """

    model_config = SettingsConfigDict(env_prefix="VIDEO_")
    yaml_section: ClassVar[str] = "video_preprocessing"

    max_window_seconds: float = Field(gt=0, le=MAX_WINDOW_SECONDS)
    analysis_fps: float = Field(gt=0)
    selection_fps: float = Field(gt=0)
    observer_image_max_width: int = Field(gt=0)
    evidence_image_max_width: int = Field(gt=0)


class IngestSettings(_EnvSettings):
    """PDF ingestion configuration.

    Attributes:
        chunk_size: Maximum number of tokens per chunk.
        pdf_path: Default rulebook PDF ingested when the local store is missing.
        title: Document title stored with the ingested rulebook.
    """

    model_config = SettingsConfigDict(env_prefix="INGEST_")
    yaml_section: ClassVar[str] = "ingest"

    chunk_size: int = Field(gt=0)
    pdf_path: Path
    title: str


class AgentOSSettings(_EnvSettings):
    """AgentOS API connection and server configuration.

    Attributes:
        timeout_seconds: Maximum seconds to wait for a workflow run.
        port: Port for the local AgentOS server.
    """

    model_config = SettingsConfigDict(env_prefix="AGENTOS_")
    yaml_section: ClassVar[str] = "agentos"

    timeout_seconds: float = Field(gt=0)
    port: int = Field(gt=0, le=65535)

    @property
    def base_url(self) -> str:
        """Return the base URL used to call the AgentOS API."""
        return f"http://127.0.0.1:{self.port}"


class EvalSettings(_EnvSettings):
    """Evaluation regression thresholds.

    Attributes:
        retrieval_min_ndcg: Minimum mean nDCG for both retrieval stages.
        retrieval_min_recall: Minimum mean expected-page recall.
        retrieval_min_mrr: Minimum mean MRR.
        retrieval_min_candidate_recall: Minimum pre-rerank candidate recall.
        retrieval_failure_min_recall: Per-case recall floor reported as a failure.
        retrieval_failure_min_ndcg: Per-case nDCG floor reported as a failure.
        clip_min_verdict_accuracy: Minimum clip verdict-label accuracy.
        clip_min_citation_recall: Minimum clip reason citation recall.
        clip_min_frame_alignment: Minimum clip evidence-frame alignment rate.
        rule_expert_min_pass_rate: Minimum Rule Expert eval pass rate.
        rule_expert_min_citation_recall: Minimum Rule Expert citation recall.
    """

    model_config = SettingsConfigDict(env_prefix="EVAL_")
    yaml_section: ClassVar[str] = "eval"

    retrieval_min_ndcg: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_min_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_min_mrr: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_min_candidate_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    retrieval_failure_min_recall: float = Field(default=1.0, ge=0.0, le=1.0)
    retrieval_failure_min_ndcg: float = Field(default=0.8, ge=0.0, le=1.0)
    clip_min_verdict_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    clip_min_citation_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    clip_min_frame_alignment: float = Field(default=0.0, ge=0.0, le=1.0)
    rule_expert_min_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    rule_expert_min_citation_recall: float = Field(default=0.0, ge=0.0, le=1.0)


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`.

    Attributes:
        llm: LLM endpoint and model settings.
        rule_expert: Rule-expert agent limits and history settings.
        retrieval: Retrieval and local store settings.
        video: Video frame extraction settings.
        ingest: PDF ingestion settings.
        agentos: AgentOS API connection settings.
        eval: Evaluation threshold settings.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    rule_expert: RuleExpertSettings = Field(default_factory=RuleExpertSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    agentos: AgentOSSettings = Field(default_factory=AgentOSSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
