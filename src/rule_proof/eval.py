import random
from dataclasses import dataclass
from math import log2
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, Field, model_validator

from rule_proof.retrieval.embeddings import Embedder
from rule_proof.retrieval.query import (
    DEFAULT_CANDIDATE_LIMIT,
    SearchHit,
    rerank_hits,
    search_chunks,
)
from rule_proof.retrieval.reranker import Reranker
from rule_proof.services.storage import DEFAULT_DB_PATH

DEFAULT_EVAL_PATH = Path("evals/nfl_rulebook.yaml")
DEFAULT_EVAL_LIMIT = 5
EXPECTED_GRADE = 2
RELATED_GRADE = 1
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0


class EvalCase(BaseModel):
    """A retrieval evaluation case with graded page relevance.

    Attributes:
        id: Short identifier for the case.
        query: Natural-language query to evaluate.
        expected_pages: One-based pages that directly answer the query (grade 2).
        related_pages: One-based pages with supporting or alternative text (grade 1).
        notes: Optional context about the expected rule or page.
    """

    id: str
    query: str
    expected_pages: list[int] = Field(min_length=1)
    related_pages: list[int] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_pages(self) -> Self:
        """Validate that page labels are positive and unique."""
        pages = self.expected_pages + self.related_pages
        if any(page <= 0 for page in pages):
            raise ValueError("Pages must be positive integers")
        if len(set(pages)) != len(pages):
            raise ValueError("Expected and related pages must be unique and disjoint")
        return self


class EvalDataset(BaseModel):
    """Collection of retrieval evaluation cases.

    Attributes:
        cases: Evaluation cases loaded from the dataset file.
    """

    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        """Validate that eval case IDs are unique."""
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("Case ids must be unique")
        return self


@dataclass(frozen=True, slots=True)
class CaseScore:
    """Retrieval metrics for one evaluation case.

    Attributes:
        ndcg: Graded page-level nDCG with expected pages at grade 2 and related pages at grade 1.
        recall: Fraction of expected pages covered by returned chunks.
        mrr: Reciprocal rank of the first relevant chunk (expected or related), or 0.0 if none.
        first_relevant_rank: One-based rank of the first relevant chunk.
        first_relevant_grade: Grade of the best page covered by the first relevant chunk.
    """

    ndcg: float
    recall: float
    mrr: float
    first_relevant_rank: int | None
    first_relevant_grade: int | None


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Scored hits for one case under one retrieval ranking.

    Attributes:
        case: Evaluation case that was run.
        hits: Top-ranked hits returned for the case.
        score: Metrics computed from the hits.
    """

    case: EvalCase
    hits: list[SearchHit]
    score: CaseScore


@dataclass(frozen=True, slots=True)
class ModeSummary:
    """Aggregate retrieval metrics for one ranking stage.

    Attributes:
        mode: Name of the ranking stage.
        ndcg: Mean graded nDCG across cases.
        recall: Mean expected-page recall across cases.
        mrr: Mean reciprocal rank across cases.
    """

    mode: str
    ndcg: float
    recall: float
    mrr: float


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Combined results of one retrieval evaluation run.

    Attributes:
        rrf: Per-case results using hybrid retrieval order before reranking.
        rerank: Per-case results using cross-encoder reranking.
        candidate_recall: Mean fraction of expected pages in the pre-rerank candidate pool.
    """

    rrf: list[CaseResult]
    rerank: list[CaseResult]
    candidate_recall: float


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load and validate retrieval evaluation cases from YAML.

    Args:
        path: YAML file containing a ``cases`` list.

    Returns:
        Validated evaluation cases in file order.

    Raises:
        ValueError: If the file cannot be parsed into a valid eval dataset.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Eval file must contain a mapping: {path}")
    return EvalDataset.model_validate(data).cases


def _case_grades(case: EvalCase) -> dict[int, int]:
    """Build a page-to-relevance-grade map for one eval case.

    Args:
        case: Evaluation case.

    Returns:
        Mapping of page number to grade.
    """
    grades = {page: EXPECTED_GRADE for page in case.expected_pages}
    grades.update({page: RELATED_GRADE for page in case.related_pages})
    return grades


def _hit_covers_page(hit: SearchHit, page: int) -> bool:
    """Return whether a hit's page span includes a page.

    Args:
        hit: Search hit with page metadata.
        page: One-based page number.

    Returns:
        True if the page is within the hit's page span.
    """
    return hit.page_start <= page <= hit.page_end


def _hit_grade(grades: dict[int, int], hit: SearchHit) -> int:
    """Return the highest relevance grade covered by a hit.

    Args:
        grades: Mapping of page number to relevance grade.
        hit: Search hit with page metadata.

    Returns:
        Highest covered grade, or 0 if no graded page is covered.
    """
    return max((grade for page, grade in grades.items() if _hit_covers_page(hit, page)), default=0)


def _ndcg(grades: dict[int, int], hits: list[SearchHit]) -> float:
    """Compute graded page-level nDCG for one case.

    Args:
        grades: Mapping of page number to relevance grade.
        hits: Ranked search hits.

    Returns:
        nDCG score for the ranking.
    """
    seen: set[int] = set()
    next_position = 1
    dcg = 0.0
    for rank, hit in enumerate(hits, start=1):
        new_pages = [
            (grade, page)
            for page, grade in grades.items()
            if page not in seen and _hit_covers_page(hit, page)
        ]
        if not new_pages:
            continue
        position = max(rank, next_position)
        for grade, page in sorted(new_pages, key=lambda item: (-item[0], item[1])):
            seen.add(page)
            dcg += grade / log2(position + 1)
            position += 1
        next_position = position
    ideal = sum(
        grade / log2(position + 1)
        for position, grade in enumerate(sorted(grades.values(), reverse=True), start=1)
    )
    return dcg / ideal


def score_hits(case: EvalCase, hits: list[SearchHit], limit: int) -> CaseScore:
    """Score top-ranked hits against a case's graded pages.

    Args:
        case: Evaluation case with expected and related pages.
        hits: Ranked hits returned for the case.
        limit: Number of top hits to evaluate.

    Returns:
        Graded nDCG, expected-page recall, MRR, and first relevant rank metrics.

    Raises:
        ValueError: If limit is not positive.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    top_hits = hits[:limit]
    grades = _case_grades(case)
    covered_expected = {
        page for page in case.expected_pages if any(_hit_covers_page(hit, page) for hit in top_hits)
    }
    first_rank: int | None = None
    first_grade: int | None = None
    for rank, hit in enumerate(top_hits, start=1):
        grade = _hit_grade(grades, hit)
        if grade > 0:
            first_rank = rank
            first_grade = grade
            break
    return CaseScore(
        ndcg=_ndcg(grades, top_hits),
        recall=len(covered_expected) / len(case.expected_pages),
        mrr=0.0 if first_rank is None else 1.0 / first_rank,
        first_relevant_rank=first_rank,
        first_relevant_grade=first_grade,
    )


def summarize(mode: str, results: list[CaseResult]) -> ModeSummary:
    """Aggregate per-case metrics for a retrieval stage.

    Args:
        mode: Name of the retrieval stage.
        results: Scored case results.

    Returns:
        Aggregate nDCG, recall, and MRR.

    Raises:
        ValueError: If results is empty.
    """
    if not results:
        raise ValueError("Cannot summarize empty results")
    total = len(results)
    return ModeSummary(
        mode=mode,
        ndcg=sum(result.score.ndcg for result in results) / total,
        recall=sum(result.score.recall for result in results) / total,
        mrr=sum(result.score.mrr for result in results) / total,
    )


def bootstrap_ndcg_delta_ci(
    rrf_results: list[CaseResult],
    rerank_results: list[CaseResult],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Compute a paired bootstrap 95% interval for the rerank minus RRF nDCG delta.

    Args:
        rrf_results: Per-case results for RRF.
        rerank_results: Per-case results for reranking.
        resamples: Number of bootstrap samples.
        seed: Random seed for deterministic output.

    Returns:
        Lower and upper 95% interval bounds.

    Raises:
        ValueError: If results are empty, unaligned, or resamples is not positive.
    """
    if not rrf_results or len(rrf_results) != len(rerank_results):
        raise ValueError("Results must be non-empty and aligned")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    deltas = [
        rerank.score.ndcg - rrf.score.ndcg
        for rrf, rerank in zip(rrf_results, rerank_results, strict=True)
    ]
    rng = random.Random(seed)
    count = len(deltas)
    means = sorted(
        sum(deltas[rng.randrange(count)] for _ in range(count)) / count for _ in range(resamples)
    )
    lower_index = max(0, int(0.025 * resamples))
    upper_index = min(resamples - 1, int(0.975 * resamples))
    return means[lower_index], means[upper_index]


def run_eval(
    cases: list[EvalCase],
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = DEFAULT_EVAL_LIMIT,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    *,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> EvalReport:
    """Run retrieval evaluation for RRF and cross-encoder reranking in one pass.

    Args:
        cases: Evaluation cases to run.
        db_path: Local LanceDB directory.
        limit: Number of ranked hits to evaluate per case.
        candidate_limit: Number of hybrid-search candidates to fetch.
        embedder: Optional preloaded embedder.
        reranker: Optional preloaded reranker.

    Returns:
        Combined report with RRF and rerank results plus candidate recall.

    Raises:
        ValueError: If cases are empty or limits are invalid.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    if candidate_limit < limit:
        raise ValueError("candidate_limit must be at least limit")
    if not cases:
        raise ValueError("At least one eval case is required")
    active_embedder = embedder or Embedder.load()
    active_reranker = reranker or Reranker.load()
    rrf_results: list[CaseResult] = []
    rerank_results: list[CaseResult] = []
    candidate_recalls: list[float] = []
    for case in cases:
        vector = active_embedder.encode_query(case.query)
        candidates = search_chunks(db_path, case.query, vector, limit=candidate_limit)
        covered = {
            page
            for page in case.expected_pages
            if any(_hit_covers_page(hit, page) for hit in candidates)
        }
        candidate_recalls.append(len(covered) / len(case.expected_pages))
        rrf_hits = candidates[:limit]
        rrf_results.append(CaseResult(case, rrf_hits, score_hits(case, rrf_hits, limit)))
        if candidates:
            scores = active_reranker.score(case.query, [hit.text for hit in candidates])
            reranked_hits = rerank_hits(candidates, scores, limit)
        else:
            reranked_hits = []
        rerank_results.append(
            CaseResult(case, reranked_hits, score_hits(case, reranked_hits, limit))
        )
    return EvalReport(
        rrf=rrf_results,
        rerank=rerank_results,
        candidate_recall=sum(candidate_recalls) / len(candidate_recalls),
    )
