from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ClipFacts(BaseModel):
    """Visible clip facts observed before rulebook lookup."""

    facts: str

    @field_validator("facts")
    @classmethod
    def _require_nonempty_facts(cls, value: str) -> str:
        """Strip and validate non-empty clip facts."""
        facts = value.strip()
        if not facts:
            raise ValueError("clip facts must not be empty")
        return facts


class ClipRuleQueries(BaseModel):
    """Rulebook search queries proposed from clip facts and question."""

    queries: list[str] = Field(min_length=1, max_length=3)

    @field_validator("queries")
    @classmethod
    def _normalize_queries(cls, values: list[str]) -> list[str]:
        """Strip, deduplicate, and validate search queries."""
        queries = list(dict.fromkeys(value.strip() for value in values if value.strip()))
        if not queries:
            raise ValueError("at least one non-empty query is required")
        return queries


VerdictLabel = Literal[
    "Penalty",
    "No penalty",
    "Touchdown",
    "No touchdown",
    "Catch",
    "Incomplete pass",
    "Fumble",
    "No fumble",
    "First down",
    "No first down",
    "Insufficient evidence",
]


class ClipVerdict(BaseModel):
    """Structured verdict for a clip review."""

    verdict: VerdictLabel
    reason: str


class ClipEvidenceFrame(BaseModel):
    """Sampled evidence frame returned to the client."""

    timestamp: float
    data_url: str


class ClipReviewResult(BaseModel):
    """Workflow result containing the verdict and sampled evidence."""

    verdict: ClipVerdict
    frames: list[ClipEvidenceFrame]
