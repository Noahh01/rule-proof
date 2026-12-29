import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rule_proof.agents.models import ClipEvidenceFrame, ClipReviewResult, ClipVerdict
from rule_proof.citations import citation_pages, extract_citations, score_citations
from rule_proof.eval import CaseResult, CaseScore, EvalCase, EvalReport
from rule_proof.eval.cli import (
    EvalCheck,
    EvalOutput,
    clip_checks,
    evaluate_clips,
    evaluate_rule_expert,
    main,
    retrieval_checks,
    rule_expert_checks,
)
from rule_proof.eval.clips import (
    ClipEvalCase,
    ClipEvalDataset,
    load_clip_eval_cases,
    run_clip_eval,
    score_clip_result,
)
from rule_proof.eval.corpus import valid_pages_from_store
from rule_proof.eval.rule_expert import (
    RuleExpertEvalCase,
    RuleExpertEvalDataset,
    answer_abstains,
    load_rule_expert_eval_cases,
    run_rule_expert_eval,
    score_rule_expert_answer,
)
from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.retrieval.query import SearchHit
from rule_proof.services.storage import (
    ChunkRecord,
    DocumentRecord,
    write_chunks,
    write_documents,
)
from rule_proof.settings import EvalSettings, Settings

ROOT = Path(__file__).resolve().parents[1]


def _hit(page: int = 1) -> SearchHit:
    return SearchHit(
        chunk_id=1,
        doc_id="doc",
        page_start=page,
        page_end=page,
        title="2026 NFL Rulebook",
        source_file="rulebook.pdf",
        source_path="/tmp/rulebook.pdf",
        text="rule text",
        relevance_score=0.5,
    )


def _case_result(ndcg: float, recall: float, mrr: float) -> CaseResult:
    case = EvalCase(id="case", query="query", expected_pages=[1])
    return CaseResult(
        case,
        [_hit()],
        CaseScore(
            ndcg=ndcg,
            recall=recall,
            mrr=mrr,
            first_relevant_rank=1,
            first_relevant_grade=2,
        ),
    )


def _clip_case(tmp_path: Path, **overrides: object) -> ClipEvalCase:
    data: dict[str, object] = {
        "id": "clip-case",
        "clip_path": tmp_path / "clip.mp4",
        "question": "Was it a catch?",
        "expected_verdict": "Catch",
        "start_seconds": 0.0,
        "end_seconds": 10.0,
        "expected_pages": [31],
    }
    data.update(overrides)
    return ClipEvalCase.model_validate(data)


def _clip_result(
    verdict: str = "Catch",
    reason: str = "Control [2026 NFL Rulebook p. 31].",
    frames: tuple[ClipEvidenceFrame, ...] = (ClipEvidenceFrame(timestamp=1.0, data_url="a"),),
) -> ClipReviewResult:
    return ClipReviewResult(
        verdict=ClipVerdict(verdict=verdict, reason=reason), frames=list(frames)
    )


def _rule_case(**overrides: object) -> RuleExpertEvalCase:
    data: dict[str, object] = {
        "id": "rule-case",
        "question": "What is a catch?",
        "expected_pages": [4],
        "required_terms": ["catch"],
    }
    data.update(overrides)
    return RuleExpertEvalCase.model_validate(data)


def test_citations_extract_pages_ranges_and_score_precision_recall() -> None:
    text = "Control [2026 NFL Rulebook p. 31] and [rules.pdf pp. 33-35]."

    assert extract_citations(text) == ("2026 NFL Rulebook p. 31", "rules.pdf pp. 33-35")
    assert citation_pages(text) == (31, 33, 34, 35)

    score = score_citations(
        text,
        expected_pages=[31, 33],
        related_pages=[34, 35],
        valid_pages=set(range(1, 36)),
    )

    assert score.has_citations is True
    assert score.precision == 1.0
    assert score.recall == 1.0
    assert score.invalid_pages == ()

    invalid = score_citations("See [rules.pdf p. 99].", [31], valid_pages={31})
    assert invalid.invalid_pages == (99,)
    assert invalid.recall == 0.0
    assert invalid.precision == 0.0


def test_citation_score_handles_missing_citations() -> None:
    score = score_citations("No citation here.", [31], valid_pages={31})

    assert score.has_citations is False
    assert score.precision == 0.0
    assert score.recall == 0.0
    assert score.invalid_pages == ()


def test_valid_pages_from_store_reads_documents_and_chunk_spans(tmp_path: Path) -> None:
    document = DocumentRecord(
        doc_id="doc",
        title="2026 NFL Rulebook",
        source_file="rulebook.pdf",
        source_path="/tmp/rulebook.pdf",
        sha256="abc",
        page_count=3,
        ingested_at="2026-01-01T00:00:00+00:00",
    )
    chunk = ChunkRecord(
        chunk_id=0,
        doc_id="doc",
        page_start=5,
        page_end=6,
        text="rule text",
        vector=[0.0] * VECTOR_DIM,
    )
    write_documents(tmp_path, [document])
    write_chunks(tmp_path, [chunk])

    assert valid_pages_from_store(tmp_path) == {1, 2, 3, 5, 6}

    empty = tmp_path / "empty"
    with pytest.raises(ValueError, match="No ingested rulebook pages"):
        valid_pages_from_store(empty)


def test_cli_clip_check_uses_derived_valid_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        eval=EvalSettings(
            _env_file=None,
            clip_min_verdict_accuracy=0.0,
            clip_min_citation_recall=0.0,
            clip_min_frame_alignment=0.0,
        ),
    )
    clip_yaml = tmp_path / "clips.yaml"
    clip_yaml.write_text(
        "cases:\n"
        "  - id: sample\n"
        "    clip_path: clip.mp4\n"
        "    question: Was it a catch?\n"
        "    expected_verdict: Catch\n"
        "    expected_pages: [31]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("rule_proof.eval.cli.valid_pages_from_store", lambda path: {31})
    invalid = evaluate_clips(
        clip_yaml,
        settings,
        reviewer=lambda case: _clip_result(reason="Control [2026 NFL Rulebook p. 99]."),
    )

    assert any("sample" in failure for failure in invalid.failures)


def test_default_rule_expert_and_clip_eval_datasets_load() -> None:
    cases = load_rule_expert_eval_cases(ROOT / "evals" / "rule_expert.yaml")

    assert len(cases) >= 10
    assert any(case.answerable for case in cases)
    assert any(not case.answerable for case in cases)
    assert all(1 <= page <= 70 for case in cases for page in case.expected_pages)

    clip_cases = load_clip_eval_cases(ROOT / "evals" / "clip_review.yaml")
    assert len(clip_cases) == 4
    assert {case.clip_path.name for case in clip_cases} == {
        "clip1.mp4",
        "clip2.mp4",
        "clip3.mp4",
        "clip4.mp4",
    }
    assert all(case.expected_verdict for case in clip_cases)


def test_clip_eval_cases_validate_and_resolve_relative_paths(tmp_path: Path) -> None:
    path = tmp_path / "clips.yaml"
    path.write_text(
        "cases:\n"
        "  - id: sample\n"
        "    clip_path: clip.mp4\n"
        "    question: Was it a catch?\n"
        "    expected_verdict: Catch\n"
        "    expected_pages: [31]\n",
        encoding="utf-8",
    )

    cases = load_clip_eval_cases(path)

    assert cases[0].clip_path == (tmp_path / "clip.mp4").resolve()
    with pytest.raises(ValueError, match="unique and disjoint"):
        ClipEvalCase(
            id="bad",
            clip_path=tmp_path / "clip.mp4",
            question="Q?",
            expected_verdict="Catch",
            expected_pages=[1],
            related_pages=[1],
        )
    with pytest.raises(ValueError, match="greater than start_seconds"):
        _clip_case(tmp_path, start_seconds=5.0, end_seconds=5.0)
    with pytest.raises(ValueError, match="question must not be empty"):
        _clip_case(tmp_path, question="  ")
    with pytest.raises(ValueError, match="Case ids must be unique"):
        ClipEvalDataset(cases=[_clip_case(tmp_path), _clip_case(tmp_path)])


def test_score_clip_result_checks_verdict_citations_and_frames(tmp_path: Path) -> None:
    case = _clip_case(tmp_path)
    passing = score_clip_result(case, _clip_result())

    assert passing.verdict_match is True
    assert passing.citations.recall == 1.0
    assert passing.frames_aligned is True
    assert passing.passed is True

    wrong = score_clip_result(
        case,
        _clip_result(
            verdict="Incomplete pass",
            reason="No control [2026 NFL Rulebook p. 31].",
            frames=(ClipEvidenceFrame(timestamp=12.0, data_url="b"),),
        ),
    )

    assert wrong.verdict_match is False
    assert wrong.frames_aligned is False
    assert wrong.passed is False

    no_frames = score_clip_result(case, _clip_result(frames=()))
    assert no_frames.frames_total == 0
    assert no_frames.frames_aligned is False
    assert no_frames.passed is False


def test_run_clip_eval_aggregates_scores_and_rejects_empty(tmp_path: Path) -> None:
    cases = [
        _clip_case(tmp_path, id="pass"),
        _clip_case(tmp_path, id="fail", expected_verdict="Penalty"),
    ]

    report = run_clip_eval(cases, lambda case: _clip_result())

    assert report.verdict_accuracy == 0.5
    assert report.citation_recall == 1.0
    assert report.frame_alignment_rate == 1.0
    assert report.pass_rate == 0.5
    assert [result.case.id for result in report.results] == ["pass", "fail"]
    with pytest.raises(ValueError, match="At least one clip"):
        run_clip_eval([], lambda case: _clip_result())


def test_rule_expert_cases_validate_answerable_and_unanswerable() -> None:
    with pytest.raises(ValueError, match="expected_pages must contain at least 1 item"):
        RuleExpertEvalCase(id="bad", question="Q?", expected_pages=[])
    with pytest.raises(ValueError, match="Unanswerable cases must not list"):
        RuleExpertEvalCase(
            id="bad",
            question="Q?",
            answerable=False,
            expected_pages=[1],
        )
    with pytest.raises(ValueError, match="Case ids must be unique"):
        RuleExpertEvalDataset(cases=[_rule_case(), _rule_case()])


def test_rule_expert_answer_scoring_pass_fail_and_abstention() -> None:
    case = _rule_case()
    good = "The rulebook defines a catch with control [2026 NFL Rulebook p. 4]."
    passed = score_rule_expert_answer(case, good, valid_pages={4})

    assert passed.passed is True
    assert passed.citations.recall == 1.0
    assert passed.citations.invalid_pages == ()
    assert passed.required_terms_matched == ("catch",)
    assert passed.abstained is False

    missing_term = score_rule_expert_answer(
        case,
        "Control matters [2026 NFL Rulebook p. 4].",
        valid_pages={4},
    )
    assert missing_term.passed is False
    assert missing_term.required_terms_missing == ("catch",)

    wrong_page = score_rule_expert_answer(
        case,
        "A catch requires control [2026 NFL Rulebook p. 5].",
        valid_pages={4, 5},
    )
    assert wrong_page.passed is False
    assert wrong_page.citations.recall == 0.0

    unanswerable = _rule_case(id="nba", answerable=False, expected_pages=[], required_terms=[])
    abstained = score_rule_expert_answer(
        unanswerable,
        "The rulebook does not cover basketball scoring.",
    )
    assert abstained.abstained is True
    assert abstained.passed is True
    assert answer_abstains("The rulebook does not cover it.") is True
    assert answer_abstains("A catch requires control.") is False


def test_run_rule_expert_eval_aggregates_metrics_and_rejects_empty() -> None:
    cases = [
        _rule_case(id="answerable"),
        _rule_case(
            id="unanswerable",
            question="What is the NBA shot clock rule?",
            answerable=False,
            expected_pages=[],
            required_terms=[],
        ),
    ]

    def answer(question: str) -> str:
        if question == "What is a catch?":
            return "A catch requires control [2026 NFL Rulebook p. 4]."
        return "The rulebook does not cover that."

    report = run_rule_expert_eval(cases, answer, valid_pages={1, 2, 3, 4})

    assert report.pass_rate == 1.0
    assert report.citation_precision == 1.0
    assert report.citation_recall == 1.0
    assert report.abstention_accuracy == 1.0
    assert report.required_term_rate == 1.0

    failing = run_rule_expert_eval(cases, lambda question: "No idea.")
    assert failing.pass_rate == 0.0
    assert failing.abstention_accuracy == 0.0
    with pytest.raises(ValueError, match="At least one Rule Expert"):
        run_rule_expert_eval([], answer)


def test_eval_cli_checks_gate_thresholds() -> None:
    thresholds = EvalSettings(
        _env_file=None,
        retrieval_min_ndcg=0.8,
        retrieval_min_recall=0.8,
        retrieval_min_mrr=0.8,
        retrieval_min_candidate_recall=0.9,
        clip_min_verdict_accuracy=0.9,
        clip_min_citation_recall=0.9,
        clip_min_frame_alignment=1.0,
        rule_expert_min_pass_rate=0.9,
        rule_expert_min_citation_recall=0.9,
    )
    report = EvalReport(
        rrf=[_case_result(0.9, 1.0, 1.0)],
        rerank=[_case_result(0.7, 0.5, 0.5)],
        candidate_recall=0.95,
    )
    checks = retrieval_checks(report, thresholds)
    assert any(not check.passed for check in checks)
    assert any(check.passed for check in checks)

    from rule_proof.eval.clips import ClipEvalReport
    from rule_proof.eval.rule_expert import RuleExpertEvalReport

    clip_report = ClipEvalReport([], 1.0, 1.0, 1.0, 1.0, 1.0)
    assert all(check.passed for check in clip_checks(clip_report, thresholds))
    rule_report = RuleExpertEvalReport([], 1.0, 1.0, 1.0, 1.0, 1.0)
    assert all(check.passed for check in rule_expert_checks(rule_report, thresholds))


def test_evaluate_clips_and_rule_expert_with_injected_predictions(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        eval=EvalSettings(
            _env_file=None,
            clip_min_verdict_accuracy=0.5,
            clip_min_citation_recall=0.5,
            clip_min_frame_alignment=1.0,
            rule_expert_min_pass_rate=0.5,
            rule_expert_min_citation_recall=0.5,
        ),
    )
    clip_yaml = tmp_path / "clips.yaml"
    clip_yaml.write_text(
        "cases:\n"
        "  - id: sample\n"
        "    clip_path: clip.mp4\n"
        "    question: Was it a catch?\n"
        "    expected_verdict: Catch\n"
        "    expected_pages: [31]\n",
        encoding="utf-8",
    )
    clip_output = evaluate_clips(
        clip_yaml,
        settings,
        reviewer=lambda case: _clip_result(),
        valid_pages={31},
    )
    assert clip_output.failures == []
    assert all(check.passed for check in clip_output.checks)

    rule_yaml = tmp_path / "rules.yaml"
    rule_yaml.write_text(
        "cases:\n"
        "  - id: catch\n"
        "    question: What is a catch?\n"
        "    expected_pages: [4]\n"
        "    required_terms: [catch]\n",
        encoding="utf-8",
    )
    rule_output = evaluate_rule_expert(
        rule_yaml,
        settings,
        answer=lambda question: "A catch needs control [2026 NFL Rulebook p. 4].",
        valid_pages={4},
    )
    assert rule_output.failures == []
    assert all(check.passed for check in rule_output.checks)
    assert "Rule expert" in rule_output.lines[0]


def test_eval_cli_main_prints_json_and_returns_gate_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outputs = {
        "evaluate_retrieval": EvalOutput(
            lines=["Retrieval"],
            checks=[EvalCheck("recall", 0.9, 0.8, True)],
            failures=[],
        ),
        "evaluate_clips": EvalOutput(["Clip"], [], []),
        "evaluate_rule_expert": EvalOutput(["Rule expert"], [], []),
    }
    monkeypatch.setattr(
        "rule_proof.eval.cli.evaluate_retrieval", lambda *args: outputs["evaluate_retrieval"]
    )
    monkeypatch.setattr(
        "rule_proof.eval.cli.evaluate_clips", lambda *args: outputs["evaluate_clips"]
    )
    monkeypatch.setattr(
        "rule_proof.eval.cli.evaluate_rule_expert",
        lambda *args, **kwargs: outputs["evaluate_rule_expert"],
    )

    code = main(["--json"], settings=SimpleNamespace())  # type: ignore[arg-type]
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["passed"] is True
    assert payload["checks"][0]["name"] == "recall"

    failures = EvalOutput(
        lines=["Retrieval"],
        checks=[EvalCheck("recall", 0.1, 0.8, False)],
        failures=["case: miss"],
    )
    monkeypatch.setattr("rule_proof.eval.cli.evaluate_retrieval", lambda *args: failures)
    code = main(["--only", "retrieval"], settings=SimpleNamespace())  # type: ignore[arg-type]
    output = capsys.readouterr().out

    assert code == 1
    assert "FAIL" in output
    assert "case: miss" in output
