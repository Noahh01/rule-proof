from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentModelConfig(BaseModel):
    """Model slug and sampling settings for an agent."""

    model_config = ConfigDict(frozen=True)

    model: str
    temperature: float = 1.0
    top_p: float = 0.95
    extra_body: dict[str, str | float | int] = Field(
        default_factory=lambda: {
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
    )


class ClipFacts(BaseModel):
    """Visible clip facts observed before rulebook lookup."""

    facts: str


class ClipRuleQueries(BaseModel):
    """Rulebook search queries proposed from clip facts and question."""

    queries: list[str] = Field(min_length=1, max_length=3)


class ClipVerdict(BaseModel):
    """Structured penalty verdict for a clip review."""

    verdict: Literal["Penalty", "No penalty", "Insufficient evidence"]
    reason: str
