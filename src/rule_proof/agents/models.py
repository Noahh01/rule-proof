from typing import Literal

from pydantic import BaseModel, Field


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
