from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"


class _EnvSettings(BaseSettings):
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
        top_p: Nucleus sampling probability.
        extra_body: Additional provider-specific request body fields.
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
    top_p: float = Field(default=0.95, gt=0, le=1)
    extra_body: dict[str, str | float | int] = Field(
        default_factory=lambda: {"reasoning_effort": "low"}
    )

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
        max_seconds: Maximum clip duration to process.
        model: YOLO detection model path or name.
        device: Inference device, or ``"auto"`` to detect CUDA/MPS/CPU.
        analysis_fps: Target analysis FPS cap; lower-FPS sources use native FPS.
        confidence: Minimum detection confidence.
        motion_smoothing_seconds: Sigma in seconds for Gaussian score smoothing.
        tracker: Ultralytics tracker configuration used for tracking.
        activity_peak_prominence_fraction: Minimum peak prominence relative to the strongest peak.
        activity_peak_min_gap_seconds: Minimum separation between activity peaks.
        activity_burst_fraction: Fraction of a peak score used to bound its burst.
        activity_selection_fps: Frame sampling rate inside selected activity bursts.
        camera_min_run_seconds: Minimum duration for a camera-motion window.
        camera_min_window_density: Minimum active-frame fraction inside a camera window.
    """

    model_config = SettingsConfigDict(env_prefix="VIDEO_")

    max_seconds: float = Field(default=30.0, gt=0)
    model: str = "data/models/yolo26s.pt"
    device: str = "auto"
    analysis_fps: float = Field(default=30.0, gt=0)
    confidence: float = Field(default=0.25, gt=0, le=1)
    motion_smoothing_seconds: float = Field(default=0.25, ge=0)
    tracker: str = "botsort.yaml"
    activity_peak_prominence_fraction: float = Field(default=0.2, gt=0, le=1)
    activity_peak_min_gap_seconds: float = Field(default=0.5, gt=0)
    activity_burst_fraction: float = Field(default=0.7, gt=0, le=1)
    activity_selection_fps: float = Field(default=10.0, gt=0)
    camera_min_run_seconds: float = Field(default=0.3, gt=0)
    camera_min_window_density: float = Field(default=0.5, gt=0, le=1)


class IngestSettings(_EnvSettings):
    """PDF ingestion configuration.

    Attributes:
        chunk_size: Maximum number of tokens per chunk.
    """

    model_config = SettingsConfigDict(env_prefix="INGEST_")

    chunk_size: int = Field(default=512, gt=0)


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


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`.

    Attributes:
        llm: LLM endpoint and model settings.
        retrieval: Retrieval and local store settings.
        video: Video frame extraction settings.
        ingest: PDF ingestion settings.
        eval: Retrieval evaluation settings.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    video: VideoSettings = Field(default_factory=VideoSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
