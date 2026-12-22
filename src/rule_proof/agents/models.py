from typing import Literal

from pydantic import BaseModel


class ClipFacts(BaseModel):
    """Visible clip facts observed before rulebook lookup."""

    facts: str


class ClipRuleQueries(BaseModel):
    """Rulebook search queries proposed from clip facts and question."""

    queries: list[str]


class ClipVerdict(BaseModel):
    """Structured penalty verdict for a clip review."""

    verdict: Literal["Penalty", "No penalty", "Insufficient evidence"]
    reason: str
