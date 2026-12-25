from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class FrameObservation(BaseModel):
    """Visible facts for one supplied clip frame."""

    timestamp: float = Field(ge=0)
    observation: str

    @field_validator("observation")
    @classmethod
    def _require_nonempty_observation(cls, value: str) -> str:
        observation = value.strip()
        if not observation:
            raise ValueError("frame observation must not be empty")
        return observation


class ClipFacts(BaseModel):
    """Visible clip facts observed before rulebook lookup."""

    frames: list[FrameObservation] = Field(min_length=1)

    @field_validator("frames")
    @classmethod
    def _require_chronological_frames(
        cls, frames: list[FrameObservation]
    ) -> list[FrameObservation]:
        if any(current.timestamp <= previous.timestamp for previous, current in pairwise(frames)):
            raise ValueError("frame observations must be in chronological order")
        return frames

    def render(self) -> str:
        """Render frame observations as timestamped lines."""
        return "\n".join(f"[{item.timestamp:.2f}s] {item.observation}" for item in self.frames)


class ClipRuleQueries(BaseModel):
    """Rulebook search queries proposed from clip facts and question."""

    queries: list[str] = Field(min_length=1, max_length=3)

    @field_validator("queries")
    @classmethod
    def _normalize_queries(cls, values: list[str]) -> list[str]:
        queries = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        if not queries:
            raise ValueError("at least one non-empty query is required")
        return queries


class ClipVerdict(BaseModel):
    """Structured penalty verdict for a clip review."""

    verdict: Literal["Penalty", "No penalty", "Insufficient evidence"]
    reason: str
