from pathlib import Path

from agno.workflow import Step, StepInput, StepOutput, Workflow

from rule_proof.agents.models import ClipFacts, ClipRuleQueries, ClipVerdict
from rule_proof.agents.observer import build_observer_agent, run_observer
from rule_proof.agents.query_planner import build_query_planner_agent, run_query_planner
from rule_proof.agents.runtime import build_chat_model, coerce_model
from rule_proof.agents.verdict import build_verdict_agent, run_verdict
from rule_proof.retrieval.multi_query import retrieve_rule_chunks
from rule_proof.retrieval.query import DEFAULT_CANDIDATE_LIMIT, DEFAULT_NEIGHBOR_HITS, SearchHit
from rule_proof.services.storage import DEFAULT_DB_PATH
from rule_proof.settings import Settings


def review_clip(
    question: str,
    frames: list[Path],
    *,
    fps: float,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 5,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    neighbor_hits: int = DEFAULT_NEIGHBOR_HITS,
    settings: Settings | None = None,
) -> ClipVerdict:
    """Run the Agno three-agent clip-review workflow.

    Args:
        question: User's question about the clip.
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute timestamps.
        db_path: LanceDB directory.
        limit: Number of merged rulebook chunks to keep.
        candidate_limit: Hybrid-search candidates per planned query.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
        settings: Optional runtime settings; defaults to environment config.

    Returns:
        Structured penalty verdict and supporting reason.

    Raises:
        ValueError: If settings, frames, or fps are invalid.
        NoRulebookResultsError: If planned queries return no rulebook chunks.
    """
    config = settings or Settings()
    observer_agent = build_observer_agent(build_chat_model(config.llm_model or "", config))
    planner_agent = build_query_planner_agent(
        build_chat_model(config.llm_query_model or config.llm_model or "", config)
    )
    verdict_agent = build_verdict_agent(
        build_chat_model(config.llm_verdict_model or config.llm_model or "", config)
    )

    def observe_step(_step_input: StepInput) -> StepOutput:
        return StepOutput(content=run_observer(observer_agent, frames, fps=fps))

    def plan_step(step_input: StepInput) -> StepOutput:
        observed = coerce_model(step_input.previous_step_content, ClipFacts, "clip facts")
        queries = run_query_planner(planner_agent, observed.facts, question)
        return StepOutput(content=ClipRuleQueries(queries=queries))

    def retrieve_step(step_input: StepInput) -> StepOutput:
        plan = coerce_model(step_input.previous_step_content, ClipRuleQueries, "rule queries")
        hits = retrieve_rule_chunks(
            plan.queries,
            db_path=db_path,
            limit=limit,
            candidate_limit=candidate_limit,
            neighbor_hits=neighbor_hits,
        )
        return StepOutput(content=hits)

    def verdict_step(step_input: StepInput) -> StepOutput:
        observed = coerce_model(
            step_input.get_step_content("observe_clip"),
            ClipFacts,
            "clip facts",
        )
        hits = step_input.previous_step_content
        if not isinstance(hits, list) or not all(isinstance(hit, SearchHit) for hit in hits):
            raise RuntimeError("Rule retrieval step returned invalid hits")
        verdict = run_verdict(verdict_agent, observed.facts, question, hits)
        return StepOutput(content=verdict)

    workflow = Workflow(
        name="clip_review",
        steps=[
            Step(name="observe_clip", executor=observe_step),
            Step(name="plan_queries", executor=plan_step),
            Step(name="retrieve_rules", executor=retrieve_step),
            Step(name="decide_verdict", executor=verdict_step),
        ],
        telemetry=False,
    )
    result = workflow.run(input=question)
    return coerce_model(result.content, ClipVerdict, "clip verdict")
