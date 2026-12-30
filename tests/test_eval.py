from pathlib import Path

import pytest

from rule_proof.eval import (
    CaseResult,
    CaseScore,
    EvalCase,
    bootstrap_ndcg_delta_ci,
    load_eval_cases,
    run_eval,
    score_hits,
    summarize,
)
from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.retrieval.query import SearchHit
from rule_proof.services.storage import (
    ChunkRecord,
    DocumentRecord,
    write_chunks,
    write_documents,
)
from rule_proof.settings import RetrievalSettings


def _hit(
    chunk_id: int,
    *,
    page_start: int = 1,
    page_end: int | None = None,
    text: str = "text",
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id="doc",
        page_start=page_start,
        page_end=page_start if page_end is None else page_end,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        text=text,
        relevance_score=0.5,
    )


def _case(expected_pages: list[int], related_pages: list[int] | None = None) -> EvalCase:
    return EvalCase(
        id="case",
        query="query",
        expected_pages=expected_pages,
        related_pages=related_pages or [],
    )


def _result(ndcg: float) -> CaseResult:
    return CaseResult(
        _case([1]),
        [],
        CaseScore(
            ndcg=ndcg,
            recall=0.0,
            mrr=0.0,
            first_relevant_rank=None,
            first_relevant_grade=None,
        ),
    )


def _record(
    chunk_id: int,
    text: str,
    vector: list[float],
    *,
    page: int,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id="doc",
        page_start=page,
        page_end=page,
        text=text,
        vector=vector,
    )


def _document() -> DocumentRecord:
    return DocumentRecord(
        doc_id="doc",
        title="doc",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        sha256="abc",
        page_count=1,
        ingested_at="2026-01-01T00:00:00+00:00",
    )


def test_load_eval_cases_reads_graded_pages(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text(
        "cases:\n"
        "  - id: sample\n"
        "    query: What is holding?\n"
        "    expected_pages: [45, 46]\n"
        "    related_pages: [47]\n",
        encoding="utf-8",
    )

    cases = load_eval_cases(path)

    assert [(case.id, case.expected_pages, case.related_pages) for case in cases] == [
        ("sample", [45, 46], [47]),
    ]


def test_load_eval_cases_rejects_duplicate_or_overlapping_pages(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text(
        "cases:\n"
        "  - id: sample\n"
        "    query: What is holding?\n"
        "    expected_pages: [45]\n"
        "    related_pages: [45]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique and disjoint"):
        load_eval_cases(path)


def test_load_eval_cases_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text("- not a mapping\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        load_eval_cases(path)


def test_load_eval_cases_rejects_empty_cases(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text("cases: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="at least 1 item"):
        load_eval_cases(path)


def test_load_eval_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text(
        "cases:\n"
        "  - id: same\n"
        "    query: One?\n"
        "    expected_pages: [1]\n"
        "  - id: same\n"
        "    query: Two?\n"
        "    expected_pages: [2]\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique"):
        load_eval_cases(path)


def test_eval_case_requires_expected_pages() -> None:
    with pytest.raises(ValueError, match="at least 1 item"):
        EvalCase(id="empty", query="query", expected_pages=[])


def test_eval_case_rejects_nonpositive_pages() -> None:
    with pytest.raises(ValueError, match="positive integers"):
        EvalCase(id="bad", query="query", expected_pages=[0])
    with pytest.raises(ValueError, match="positive integers"):
        EvalCase(id="bad", query="query", expected_pages=[1], related_pages=[-2])


def test_default_eval_dataset_is_valid() -> None:
    path = Path(__file__).resolve().parents[1] / "evals" / "nfl_rulebook.yaml"

    cases = load_eval_cases(path)

    assert len(cases) >= 100
    assert all(case.expected_pages for case in cases)
    assert len({case.id for case in cases}) == len(cases)
    assert any(case.related_pages for case in cases)
    covered_pages = {page for case in cases for page in case.expected_pages + case.related_pages}
    assert covered_pages == set(range(1, 71))
    defensive_holding = next(case for case in cases if case.id == "defensive_holding")
    assert defensive_holding.expected_pages == [32, 46]
    penalty_reviewable = next(case for case in cases if case.id == "penalty_reviewable")
    assert penalty_reviewable.expected_pages == [61, 64]


def test_score_hits_finds_expected_page_in_chunk_range() -> None:
    hits = [_hit(0, page_start=49), _hit(1, page_start=50, page_end=51)]

    score = score_hits(_case([50]), hits, limit=5)

    assert score.recall == 1.0
    assert score.mrr == 0.5
    assert score.ndcg == pytest.approx(0.6309, abs=1e-4)
    assert score.first_relevant_rank == 2
    assert score.first_relevant_grade == 2


def test_score_hits_rewards_expected_page_over_related_page() -> None:
    hits = [_hit(0, page_start=49), _hit(1, page_start=50)]

    score = score_hits(_case([50], related_pages=[49]), hits, limit=5)

    assert score.recall == 1.0
    assert score.mrr == 1.0
    assert score.ndcg == pytest.approx(0.8597, abs=1e-4)
    assert score.first_relevant_rank == 1
    assert score.first_relevant_grade == 1


def test_score_hits_scores_chunk_spanning_multiple_expected_pages() -> None:
    hits = [_hit(0, page_start=48, page_end=49)]

    score = score_hits(_case([48, 49]), hits, limit=5)

    assert score.recall == 1.0
    assert score.mrr == 1.0
    assert score.ndcg == 1.0
    assert score.first_relevant_rank == 1


def test_score_hits_tracks_multi_page_recall() -> None:
    hits = [_hit(0, page_start=48), _hit(1, page_start=50)]

    score = score_hits(_case([48, 49]), hits, limit=5)

    assert score.recall == 0.5
    assert score.mrr == 1.0
    assert score.ndcg == pytest.approx(0.6131, abs=1e-4)
    assert score.first_relevant_rank == 1


def test_score_hits_reports_miss() -> None:
    hits = [_hit(0, page_start=49)]

    score = score_hits(_case([50]), hits, limit=5)

    assert score.recall == 0.0
    assert score.mrr == 0.0
    assert score.ndcg == 0.0
    assert score.first_relevant_rank is None
    assert score.first_relevant_grade is None


def test_score_hits_with_no_hits_scores_zero() -> None:
    score = score_hits(_case([50], related_pages=[49]), [], limit=5)

    assert score.recall == 0.0
    assert score.mrr == 0.0
    assert score.ndcg == 0.0
    assert score.first_relevant_rank is None
    assert score.first_relevant_grade is None


def test_score_hits_ignores_hits_beyond_limit() -> None:
    hits = [_hit(0, page_start=49), _hit(1, page_start=50)]

    score = score_hits(_case([50]), hits, limit=1)

    assert score.recall == 0.0
    assert score.mrr == 0.0
    assert score.ndcg == 0.0
    assert score.first_relevant_rank is None
    assert score.first_relevant_grade is None


def test_score_hits_related_only_has_no_recall_but_positive_ndcg_and_mrr() -> None:
    hits = [_hit(0, page_start=49)]

    score = score_hits(_case([50], related_pages=[49]), hits, limit=5)

    assert score.recall == 0.0
    assert score.mrr == 1.0
    assert score.ndcg == pytest.approx(0.3801, abs=1e-4)
    assert score.first_relevant_rank == 1
    assert score.first_relevant_grade == 1


def test_score_hits_rejects_nonpositive_limit() -> None:
    with pytest.raises(ValueError, match="limit must be positive"):
        score_hits(_case([50]), [_hit(0, page_start=50)], limit=0)


def test_summarize_averages_case_metrics() -> None:
    case = _case([50])
    results = [
        CaseResult(
            case,
            [],
            CaseScore(
                ndcg=1.0,
                recall=1.0,
                mrr=1.0,
                first_relevant_rank=1,
                first_relevant_grade=2,
            ),
        ),
        CaseResult(
            case,
            [],
            CaseScore(
                ndcg=0.5,
                recall=0.5,
                mrr=0.0,
                first_relevant_rank=None,
                first_relevant_grade=None,
            ),
        ),
    ]

    summary = summarize("rrf", results)

    assert summary.mode == "rrf"
    assert summary.ndcg == 0.75
    assert summary.recall == 0.75
    assert summary.mrr == 0.5


def test_summarize_rejects_empty_results() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarize("rrf", [])


def test_bootstrap_ndcg_delta_ci_is_deterministic_and_positive_for_consistent_gain() -> None:
    rrf = [_result(0.5) for _ in range(4)]
    rerank = [_result(value) for value in (0.6, 0.7, 0.8, 0.9)]

    interval = bootstrap_ndcg_delta_ci(rrf, rerank, resamples=200, seed=7)

    assert interval == bootstrap_ndcg_delta_ci(rrf, rerank, resamples=200, seed=7)
    assert 0.0 < interval[0] <= interval[1]


def test_bootstrap_ndcg_delta_ci_rejects_misaligned_results() -> None:
    with pytest.raises(ValueError, match="aligned"):
        bootstrap_ndcg_delta_ci(
            [_result(0.0)],
            [_result(0.0), _result(0.0)],
            resamples=10,
            seed=0,
        )


def test_run_eval_rejects_invalid_limits() -> None:
    invalid = RetrievalSettings(_env_file=None, limit=5, candidate_limit=4)
    with pytest.raises(ValueError, match="at least limit"):
        run_eval([_case([1])], invalid)

    settings = RetrievalSettings(_env_file=None, limit=5, candidate_limit=20)
    with pytest.raises(ValueError, match="At least one"):
        run_eval([], settings)

    with pytest.raises(ValueError, match="greater than 0"):
        RetrievalSettings(_env_file=None, limit=0)


def test_run_eval_compares_rrf_and_rerank(tmp_path: Path) -> None:
    vector_a = [1.0] + [0.0] * (VECTOR_DIM - 1)
    vector_b = [0.0, 1.0] + [0.0] * (VECTOR_DIM - 2)
    write_documents(tmp_path, [_document()])
    write_chunks(
        tmp_path,
        [
            _record(0, "alpha answer", vector_a, page=1),
            _record(1, "beta distraction", vector_b, page=2),
        ],
    )

    class _FakeEmbedder:
        def encode_query(self, text: str) -> list[float]:
            return vector_a

    class _FakeReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [0.1 if "alpha" in text else 0.9 for text in texts]

    cases = [EvalCase(id="alpha", query="alpha", expected_pages=[1])]
    settings = RetrievalSettings(
        _env_file=None,
        db_path=tmp_path,
        limit=1,
        candidate_limit=2,
    )

    report = run_eval(
        cases,
        settings,
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    assert report.rrf[0].score.ndcg == 1.0
    assert report.rrf[0].hits[0].chunk_id == 0
    assert report.rerank[0].score.ndcg == 0.0
    assert report.rerank[0].hits[0].chunk_id == 1
    assert report.candidate_recall == 1.0


def test_run_eval_scores_cases_with_no_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rule_proof.retrieval.service.search_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("rule_proof.retrieval.service.load_documents", lambda db: {})

    class _FakeEmbedder:
        def encode_query(self, text: str) -> list[float]:
            return [1.0] * VECTOR_DIM

    class _FakeReranker:
        def score(self, query: str, texts: list[str]) -> list[float]:
            raise AssertionError("reranker should not run without candidates")

    settings = RetrievalSettings(_env_file=None, db_path=tmp_path)
    report = run_eval(
        [_case([1])],
        settings,
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    for result in (report.rrf[0], report.rerank[0]):
        assert result.hits == []
        assert result.score.recall == 0.0
        assert result.score.ndcg == 0.0
        assert result.score.mrr == 0.0
        assert result.score.first_relevant_rank is None
    assert report.candidate_recall == 0.0
