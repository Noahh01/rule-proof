from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from rule_proof.eval.citations import CitationScore, score_citations

_ABSTAIN_PHRASES = (
    "does not clearly cover",
    "does not cover",
    "not covered",
    "no relevant rulebook",
    "cannot answer",
    "not enough information",
    "insufficient information",
    "not in the rulebook",
    "does not specify",
    "rulebook does not",
)


class RuleExpertEvalCase(BaseModel):
    """A Rule Expert question with expected citations and answer terms.

    Attributes:
        id: Short identifier for the case.
        question: User question to evaluate.
        answerable: Whether the rulebook answers the question.
        expected_pages: Rulebook pages the answer should cite.
        related_pages: Optional supporting citation pages.
        required_terms: Case-insensitive terms expected in a correct answer.
        notes: Optional context about the expected answer.
    """

    id: str
    question: str
    answerable: bool = True
    expected_pages: list[int] = Field(default_factory=list)
    related_pages: list[int] = Field(default_factory=list)
    required_terms: list[str] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_case(self) -> RuleExpertEvalCase:
        """Validate question, pages, and answerable/unanswerable consistency."""
        if not self.question.strip():
            raise ValueError("question must not be empty")
        pages = self.expected_pages + self.related_pages
        if any(page <= 0 for page in pages):
            raise ValueError("Pages must be positive integers")
        if len(set(pages)) != len(pages):
            raise ValueError("Expected and related pages must be unique and disjoint")
        if self.answerable and not self.expected_pages:
            raise ValueError("expected_pages must contain at least 1 item")
        if not self.answerable and pages:
            raise ValueError("Unanswerable cases must not list expected or related pages")
        return self


class RuleExpertEvalDataset(BaseModel):
    """Collection of Rule Expert evaluation cases.

    Attributes:
        cases: Evaluation cases loaded from the Rule Expert dataset file.
    """

    cases: list[RuleExpertEvalCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> RuleExpertEvalDataset:
        """Validate that Rule Expert eval case IDs are unique."""
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case ids must be unique")
        return self


@dataclass(frozen=True, slots=True)
class RuleExpertCaseScore:
    """Deterministic scores for one Rule Expert answer.

    Attributes:
        citations: Citation precision, recall, and validity metrics.
        required_terms_matched: Expected terms found in the answer.
        required_terms_missing: Expected terms not found in the answer.
        abstained: Whether the answer declined because the rulebook lacks support.
        passed: Whether deterministic checks passed.
    """

    citations: CitationScore
    required_terms_matched: tuple[str, ...]
    required_terms_missing: tuple[str, ...]
    abstained: bool
    passed: bool


@dataclass(frozen=True, slots=True)
class RuleExpertCaseResult:
    """Answer and score for one Rule Expert evaluation case.

    Attributes:
        case: Evaluation case that was run.
        answer: Assistant answer text.
        score: Computed scores for the answer.
    """

    case: RuleExpertEvalCase
    answer: str
    score: RuleExpertCaseScore


@dataclass(frozen=True, slots=True)
class RuleExpertEvalReport:
    """Aggregate metrics for a Rule Expert evaluation run.

    Attributes:
        results: Per-case results and scores.
        pass_rate: Fraction of fully passing cases.
        citation_precision: Mean citation precision across answerable cases.
        citation_recall: Mean citation recall across answerable cases.
        abstention_accuracy: Fraction of unanswerable cases that abstained.
        required_term_rate: Mean required-term match rate across answerable cases.
    """

    results: list[RuleExpertCaseResult]
    pass_rate: float
    citation_precision: float
    citation_recall: float
    abstention_accuracy: float | None
    required_term_rate: float


AnswerFn = Callable[[str], str]


def load_rule_expert_eval_cases(path: Path) -> list[RuleExpertEvalCase]:
    """Load Rule Expert evaluation cases from YAML.

    Args:
        path: YAML file containing a ``cases`` list.

    Returns:
        Validated Rule Expert evaluation cases.

    Raises:
        ValueError: If the file cannot be parsed into a valid dataset.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Eval file must contain a mapping: {path}")
    return RuleExpertEvalDataset.model_validate(data).cases


def answer_abstains(text: str) -> bool:
    """Return whether an answer declines because the rulebook lacks support.

    Args:
        text: Assistant answer text.

    Returns:
        True if the answer contains a clear abstention phrase.
    """
    lowered = text.lower()
    return any(phrase in lowered for phrase in _ABSTAIN_PHRASES)


def score_rule_expert_answer(
    case: RuleExpertEvalCase,
    answer: str,
    *,
    valid_pages: set[int] | None = None,
) -> RuleExpertCaseScore:
    """Score one Rule Expert answer against a case.

    Args:
        case: Expected Rule Expert evaluation case.
        answer: Assistant answer text.
        valid_pages: Optional corpus pages for invalid-citation detection.

    Returns:
        Citation, required-term, and abstention scores.
    """
    citations = score_citations(
        answer,
        case.expected_pages,
        case.related_pages,
        valid_pages=valid_pages,
    )
    lowered = answer.lower()
    matched = tuple(term for term in case.required_terms if term.lower() in lowered)
    missing = tuple(term for term in case.required_terms if term.lower() not in lowered)
    abstained = answer_abstains(answer)
    if case.answerable:
        passed = (
            not missing
            and citations.has_citations
            and not citations.invalid_pages
            and citations.recall == 1.0
        )
    else:
        passed = abstained
    return RuleExpertCaseScore(
        citations=citations,
        required_terms_matched=matched,
        required_terms_missing=missing,
        abstained=abstained,
        passed=passed,
    )


def run_rule_expert_eval(
    cases: list[RuleExpertEvalCase],
    answer_fn: AnswerFn,
    *,
    valid_pages: set[int] | None = None,
) -> RuleExpertEvalReport:
    """Run Rule Expert evaluation cases through an answer callable.

    Args:
        cases: Rule Expert evaluation cases to run.
        answer_fn: Callable that answers one question.
        valid_pages: Optional corpus pages for invalid-citation detection.

    Returns:
        Per-case results and aggregate Rule Expert metrics.

    Raises:
        ValueError: If cases is empty.
    """
    if not cases:
        raise ValueError("At least one Rule Expert eval case is required")
    results: list[RuleExpertCaseResult] = []
    for case in cases:
        answer = answer_fn(case.question)
        score = score_rule_expert_answer(case, answer, valid_pages=valid_pages)
        results.append(RuleExpertCaseResult(case, answer, score))

    total = len(results)
    answerable = [result for result in results if result.case.answerable]
    unanswerable = [result for result in results if not result.case.answerable]
    return RuleExpertEvalReport(
        results=results,
        pass_rate=sum(result.score.passed for result in results) / total,
        citation_precision=(
            sum(result.score.citations.precision for result in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        citation_recall=(
            sum(result.score.citations.recall for result in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        abstention_accuracy=(
            sum(result.score.abstained for result in unanswerable) / len(unanswerable)
            if unanswerable
            else None
        ),
        required_term_rate=(
            sum(
                len(result.score.required_terms_matched) / len(result.case.required_terms)
                if result.case.required_terms
                else 1.0
                for result in answerable
            )
            / len(answerable)
            if answerable
            else 0.0
        ),
    )
