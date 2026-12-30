from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from rule_proof.agents.models import ClipReviewResult, VerdictLabel
from rule_proof.eval.citations import CitationScore, score_citations


class ClipEvalCase(BaseModel):
    """A ruled clip with expected verdict, citations, and action window.

    Attributes:
        id: Short identifier for the case.
        clip_path: Clip file path, resolved relative to the dataset when loaded.
        question: Question to review the clip against.
        expected_verdict: Expected structured verdict label.
        start_seconds: Start of the action window in seconds.
        end_seconds: Optional end of the action window in seconds.
        expected_pages: Rulebook pages the reason should cite.
        related_pages: Optional supporting citation pages.
        notes: Optional context about the expected ruling.
    """

    id: str
    clip_path: Path
    question: str
    expected_verdict: VerdictLabel
    start_seconds: float = Field(default=0.0, ge=0.0)
    end_seconds: float | None = Field(default=None, gt=0.0)
    expected_pages: list[int] = Field(default_factory=list)
    related_pages: list[int] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_case(self) -> ClipEvalCase:
        """Validate page labels, window order, and non-empty question."""
        if not self.question.strip():
            raise ValueError("question must not be empty")
        pages = self.expected_pages + self.related_pages
        if any(page <= 0 for page in pages):
            raise ValueError("Pages must be positive integers")
        if len(set(pages)) != len(pages):
            raise ValueError("Expected and related pages must be unique and disjoint")
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class ClipEvalDataset(BaseModel):
    """Collection of clip-review evaluation cases.

    Attributes:
        cases: Evaluation cases loaded from the clip dataset file.
    """

    cases: list[ClipEvalCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> ClipEvalDataset:
        """Validate that clip eval case IDs are unique."""
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case ids must be unique")
        return self


@dataclass(frozen=True, slots=True)
class ClipCaseScore:
    """Scores for one clip review against its expected ruling.

    Attributes:
        verdict_match: Whether the returned verdict label matched.
        citations: Citation precision, recall, and validity metrics.
        frames_total: Number of evidence frames returned.
        frames_in_window: Number of returned frames inside the action window.
        frames_aligned: Whether frames exist and all fall inside the window.
        passed: Whether verdict, citations, and frame alignment all passed.
    """

    verdict_match: bool
    citations: CitationScore
    frames_total: int
    frames_in_window: int
    frames_aligned: bool
    passed: bool


@dataclass(frozen=True, slots=True)
class ClipCaseResult:
    """Result and score for one clip evaluation case.

    Attributes:
        case: Evaluation case that was run.
        review: Clip review result returned by the reviewer.
        score: Computed scores for the result.
    """

    case: ClipEvalCase
    review: ClipReviewResult
    score: ClipCaseScore


@dataclass(frozen=True, slots=True)
class ClipEvalReport:
    """Aggregate metrics for a clip-review evaluation run.

    Attributes:
        results: Per-case results and scores.
        verdict_accuracy: Fraction of cases with the expected verdict label.
        citation_precision: Mean citation precision across cases.
        citation_recall: Mean citation recall across cases.
        frame_alignment_rate: Fraction of cases with all frames in-window.
        pass_rate: Fraction of fully passing cases.
    """

    results: list[ClipCaseResult]
    verdict_accuracy: float
    citation_precision: float
    citation_recall: float
    frame_alignment_rate: float
    pass_rate: float


ClipReviewer = Callable[[ClipEvalCase], ClipReviewResult]


def load_clip_eval_cases(path: Path) -> list[ClipEvalCase]:
    """Load clip-review evaluation cases from YAML.

    Args:
        path: YAML file containing a ``cases`` list.

    Returns:
        Validated cases with relative clip paths resolved from the YAML file.

    Raises:
        ValueError: If the file cannot be parsed into a valid clip dataset.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Eval file must contain a mapping: {path}")
    cases = ClipEvalDataset.model_validate(data).cases
    return [
        case.model_copy(update={"clip_path": (path.parent / case.clip_path).resolve()})
        for case in cases
    ]


def score_clip_result(
    case: ClipEvalCase,
    result: ClipReviewResult,
    *,
    valid_pages: set[int] | None = None,
) -> ClipCaseScore:
    """Score one clip-review result against a case.

    Args:
        case: Expected clip-review evaluation case.
        result: Review result returned by the workflow.
        valid_pages: Optional corpus pages for invalid-citation detection.

    Returns:
        Verdict, citation, and evidence-frame scores.
    """
    citations = score_citations(
        result.verdict.reason,
        case.expected_pages,
        case.related_pages,
        valid_pages=valid_pages,
    )
    window_end = case.end_seconds if case.end_seconds is not None else float("inf")
    frames_total = len(result.frames)
    frames_in_window = sum(
        1 for frame in result.frames if case.start_seconds <= frame.timestamp <= window_end
    )
    frames_aligned = frames_total > 0 and frames_in_window == frames_total
    verdict_match = result.verdict.verdict == case.expected_verdict
    citation_ok = not citations.invalid_pages and (
        not case.expected_pages or citations.recall == 1.0
    )
    return ClipCaseScore(
        verdict_match=verdict_match,
        citations=citations,
        frames_total=frames_total,
        frames_in_window=frames_in_window,
        frames_aligned=frames_aligned,
        passed=verdict_match and citation_ok and frames_aligned,
    )


def run_clip_eval(
    cases: list[ClipEvalCase],
    reviewer: ClipReviewer,
    *,
    valid_pages: set[int] | None = None,
) -> ClipEvalReport:
    """Run clip-review evaluation cases through a reviewer callable.

    Args:
        cases: Clip evaluation cases to run.
        reviewer: Callable that reviews one case and returns its result.
        valid_pages: Optional corpus pages for invalid-citation detection.

    Returns:
        Per-case results and aggregate clip evaluation metrics.

    Raises:
        ValueError: If cases is empty.
    """
    if not cases:
        raise ValueError("At least one clip eval case is required")
    results: list[ClipCaseResult] = []
    for case in cases:
        review = reviewer(case)
        results.append(
            ClipCaseResult(case, review, score_clip_result(case, review, valid_pages=valid_pages))
        )
    total = len(results)
    return ClipEvalReport(
        results=results,
        verdict_accuracy=sum(result.score.verdict_match for result in results) / total,
        citation_precision=sum(result.score.citations.precision for result in results) / total,
        citation_recall=sum(result.score.citations.recall for result in results) / total,
        frame_alignment_rate=sum(result.score.frames_aligned for result in results) / total,
        pass_rate=sum(result.score.passed for result in results) / total,
    )
