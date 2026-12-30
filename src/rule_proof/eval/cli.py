import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from agno.db.in_memory import InMemoryDb

from rule_proof.agents.rule_expert import build_rule_expert_agent
from rule_proof.eval.clips import (
    ClipEvalReport,
    ClipReviewer,
    load_clip_eval_cases,
    run_clip_eval,
)
from rule_proof.eval.corpus import valid_pages_from_store
from rule_proof.eval.retrieval import (
    EvalReport,
    load_eval_cases,
    run_eval,
    summarize,
)
from rule_proof.eval.rule_expert import (
    AnswerFn,
    RuleExpertEvalReport,
    load_rule_expert_eval_cases,
    run_rule_expert_eval,
)
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.settings import EvalSettings, Settings
from rule_proof.workflows import ClipReviewService

EVALS_DIR = Path(__file__).resolve().parents[3] / "evals"


@dataclass(frozen=True, slots=True)
class EvalCheck:
    """One threshold check in an evaluation report.

    Attributes:
        name: Human-readable metric name.
        value: Measured metric value.
        minimum: Required minimum value.
        passed: Whether value meets the minimum.
    """

    name: str
    value: float
    minimum: float
    passed: bool


@dataclass(frozen=True, slots=True)
class EvalOutput:
    """Collected evaluation sections for one CLI run.

    Attributes:
        lines: Human-readable report sections.
        checks: Threshold checks to gate the exit code.
        failures: Per-case failure descriptions.
    """

    lines: list[str]
    checks: list[EvalCheck]
    failures: list[str]


def _check(name: str, value: float, minimum: float) -> EvalCheck:
    return EvalCheck(name=name, value=value, minimum=minimum, passed=value >= minimum)


def retrieval_checks(report: EvalReport, thresholds: EvalSettings) -> list[EvalCheck]:
    """Build retrieval threshold checks for a report.

    Args:
        report: Retrieval evaluation report.
        thresholds: Evaluation threshold settings.

    Returns:
        Threshold checks for RRF, rerank, and candidate recall.
    """
    rrf = summarize("rrf", report.rrf)
    rerank = summarize("rerank", report.rerank)
    return [
        _check("rrf nDCG", rrf.ndcg, thresholds.retrieval_min_ndcg),
        _check("rerank nDCG", rerank.ndcg, thresholds.retrieval_min_ndcg),
        _check("rrf recall", rrf.recall, thresholds.retrieval_min_recall),
        _check("rerank recall", rerank.recall, thresholds.retrieval_min_recall),
        _check("rrf MRR", rrf.mrr, thresholds.retrieval_min_mrr),
        _check("rerank MRR", rerank.mrr, thresholds.retrieval_min_mrr),
        _check(
            "candidate recall", report.candidate_recall, thresholds.retrieval_min_candidate_recall
        ),
    ]


def clip_checks(report: ClipEvalReport, thresholds: EvalSettings) -> list[EvalCheck]:
    """Build clip-review threshold checks for a report.

    Args:
        report: Clip evaluation report.
        thresholds: Evaluation threshold settings.

    Returns:
        Threshold checks for verdict accuracy, citations, and frame alignment.
    """
    return [
        _check("verdict accuracy", report.verdict_accuracy, thresholds.clip_min_verdict_accuracy),
        _check("citation recall", report.citation_recall, thresholds.clip_min_citation_recall),
        _check("frame alignment", report.frame_alignment_rate, thresholds.clip_min_frame_alignment),
    ]


def rule_expert_checks(report: RuleExpertEvalReport, thresholds: EvalSettings) -> list[EvalCheck]:
    """Build Rule Expert threshold checks for a report.

    Args:
        report: Rule Expert evaluation report.
        thresholds: Evaluation threshold settings.

    Returns:
        Threshold checks for pass rate and citation recall.
    """
    return [
        _check("pass rate", report.pass_rate, thresholds.rule_expert_min_pass_rate),
        _check(
            "citation recall",
            report.citation_recall,
            thresholds.rule_expert_min_citation_recall,
        ),
    ]


def evaluate_retrieval(dataset_path: Path, settings: Settings) -> EvalOutput:
    """Run retrieval evaluation and collect threshold checks and failures.

    Args:
        dataset_path: Retrieval eval YAML path.
        settings: Application settings.

    Returns:
        Report lines, threshold checks, and failed case descriptions.
    """
    cases = load_eval_cases(dataset_path)
    report = run_eval(cases, settings.retrieval)
    rrf = summarize("rrf", report.rrf)
    rerank = summarize("rerank", report.rerank)
    lines = [
        f"Retrieval ({dataset_path.name}, {len(cases)} cases)",
        f"  RRF:     nDCG={rrf.ndcg:.3f} recall={rrf.recall:.3f} MRR={rrf.mrr:.3f}",
        f"  Rerank:  nDCG={rerank.ndcg:.3f} recall={rerank.recall:.3f} MRR={rerank.mrr:.3f}",
        f"  Candidate recall: {report.candidate_recall:.3f}",
    ]
    failures = [
        f"{result.case.id}: rerank recall={result.score.recall:.2f} nDCG={result.score.ndcg:.2f}"
        for result in report.rerank
        if result.score.recall < 1.0 or result.score.ndcg < 0.8
    ]
    return EvalOutput(
        lines=lines,
        checks=retrieval_checks(report, settings.eval),
        failures=failures,
    )


def evaluate_clips(
    dataset_path: Path,
    settings: Settings,
    *,
    reviewer: ClipReviewer | None = None,
    valid_pages: set[int] | None = None,
) -> EvalOutput:
    """Run clip-review evaluation and collect threshold checks and failures.

    Args:
        dataset_path: Clip eval YAML path.
        settings: Application settings.
        reviewer: Optional reviewer callable; defaults to the live workflow.
        valid_pages: Optional corpus pages; derived from LanceDB when omitted.

    Returns:
        Report lines, threshold checks, and failed case descriptions.
    """
    cases = load_clip_eval_cases(dataset_path)
    if not cases:
        return EvalOutput(["Clip review: no cases configured; skipping."], [], [])
    if reviewer is None:
        service = ClipReviewService(
            llm=settings.llm,
            retrieval=settings.retrieval,
            video=settings.video,
        )
        reviewer = lambda case: service.review(  # noqa: E731
            case.question,
            case.clip_path,
            start_seconds=case.start_seconds,
            end_seconds=case.end_seconds,
        )
    pages = (
        valid_pages
        if valid_pages is not None
        else valid_pages_from_store(settings.retrieval.db_path)
    )
    report = run_clip_eval(cases, reviewer, valid_pages=pages)
    lines = [
        f"Clip review ({dataset_path.name}, {len(cases)} cases)",
        f"  verdict accuracy={report.verdict_accuracy:.3f} pass rate={report.pass_rate:.3f}",
        f"  citation precision={report.citation_precision:.3f} recall={report.citation_recall:.3f}",
        f"  frame alignment={report.frame_alignment_rate:.3f}",
    ]
    failures = [
        f"{result.case.id}: verdict_match={result.score.verdict_match} "
        f"citation_recall={result.score.citations.recall:.2f} "
        f"frames_aligned={result.score.frames_aligned}"
        for result in report.results
        if not result.score.passed
    ]
    return EvalOutput(lines=lines, checks=clip_checks(report, settings.eval), failures=failures)


def _live_rule_expert_answer(settings: Settings) -> AnswerFn:
    retrieval = RetrievalService(settings.retrieval)
    models = ChatModelService(settings.llm)
    model = models.build(
        settings.llm.rule_expert.model,
        temperature=settings.llm.rule_expert.temperature,
        timeout_seconds=settings.llm.rule_expert.timeout_seconds,
        reasoning=settings.llm.rule_expert.reasoning,
    )

    def answer(question: str) -> str:
        agent = build_rule_expert_agent(
            model,
            retrieval=retrieval,
            db=InMemoryDb(),
        )
        response = agent.run(question)
        content = response.content
        return content if isinstance(content, str) else str(content)

    return answer


def evaluate_rule_expert(
    dataset_path: Path,
    settings: Settings,
    *,
    answer: AnswerFn | None = None,
    valid_pages: set[int] | None = None,
) -> EvalOutput:
    """Run Rule Expert evaluation and collect threshold checks and failures.

    Args:
        dataset_path: Rule Expert eval YAML path.
        settings: Application settings.
        answer: Optional answer callable; defaults to the live agent.
        valid_pages: Optional corpus pages; derived from LanceDB when omitted.

    Returns:
        Report lines, threshold checks, and failed case descriptions.
    """
    cases = load_rule_expert_eval_cases(dataset_path)
    if not cases:
        return EvalOutput(["Rule expert: no cases configured; skipping."], [], [])
    resolved_answer = answer or _live_rule_expert_answer(settings)
    pages = (
        valid_pages
        if valid_pages is not None
        else valid_pages_from_store(settings.retrieval.db_path)
    )
    report = run_rule_expert_eval(cases, resolved_answer, valid_pages=pages)
    abstention = report.abstention_accuracy if report.abstention_accuracy is not None else 0.0
    lines = [
        f"Rule expert ({dataset_path.name}, {len(cases)} cases)",
        f"  pass rate={report.pass_rate:.3f} "
        f"citation precision={report.citation_precision:.3f} "
        f"recall={report.citation_recall:.3f}",
        f"  required terms={report.required_term_rate:.3f} abstention={abstention:.3f}",
    ]
    failures = [
        f"{result.case.id}: passed={result.score.passed} "
        f"missing_terms={list(result.score.required_terms_missing)} "
        f"abstained={result.score.abstained} "
        f"citations={list(result.score.citations.cited_pages)}"
        for result in report.results
        if not result.score.passed
    ]
    return EvalOutput(
        lines=lines, checks=rule_expert_checks(report, settings.eval), failures=failures
    )


def _format_output(output: EvalOutput) -> list[str]:
    lines = list(output.lines)
    failures = output.failures
    if failures:
        lines.append("  Failures:")
        lines.extend(f"    - {failure}" for failure in failures[:20])
        if len(failures) > 20:
            lines.append(f"    ... {len(failures) - 20} more")
    if output.checks:
        lines.append("  Checks:")
        for check in output.checks:
            status = "PASS" if check.passed else "FAIL"
            lines.append(
                f"    [{status}] {check.name}: {check.value:.3f} (min {check.minimum:.3f})"
            )
    return lines


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> int:
    """Run evaluation suites and return a process exit code.

    Args:
        argv: Optional CLI arguments.
        settings: Optional preloaded settings.

    Returns:
        0 when all checks pass, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Run rule-proof evaluation suites.")
    parser.add_argument(
        "--only",
        choices=("all", "retrieval", "clip", "rule-expert"),
        default="all",
        help="Evaluation suite to run.",
    )
    parser.add_argument("--retrieval-dataset", type=Path, default=EVALS_DIR / "nfl_rulebook.yaml")
    parser.add_argument("--clip-dataset", type=Path, default=EVALS_DIR / "clip_review.yaml")
    parser.add_argument("--rule-expert-dataset", type=Path, default=EVALS_DIR / "rule_expert.yaml")
    parser.add_argument("--json", action="store_true", help="Print JSON report output.")
    args = parser.parse_args(argv)
    resolved = settings or Settings()

    outputs: list[EvalOutput] = []
    if args.only in ("all", "retrieval"):
        outputs.append(evaluate_retrieval(args.retrieval_dataset, resolved))
    if args.only in ("all", "clip"):
        outputs.append(evaluate_clips(args.clip_dataset, resolved))
    if args.only in ("all", "rule-expert"):
        outputs.append(evaluate_rule_expert(args.rule_expert_dataset, resolved))

    checks = [check for output in outputs for check in output.checks]
    failures = [failure for output in outputs for failure in output.failures]
    passed = all(check.passed for check in checks)
    if args.json:
        payload = {
            "passed": passed,
            "checks": [asdict(check) for check in checks],
            "failures": failures,
            "lines": [line for output in outputs for line in output.lines],
        }
        print(json.dumps(payload, indent=2))
    else:
        for output in outputs:
            print("\n".join(_format_output(output)))
        print(f"\nEvaluation {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
