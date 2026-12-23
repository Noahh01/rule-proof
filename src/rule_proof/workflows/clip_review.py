from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from agno.agent import Agent
from agno.workflow import Step, StepInput, StepOutput, Workflow
from pydantic import SecretStr

from rule_proof.agents.clip_observer import (
    ObserverModelConfig,
    build_clip_observer_agent,
    run_clip_observer,
)
from rule_proof.agents.clip_query_planner import (
    QueryPlannerModelConfig,
    build_clip_query_planner_agent,
    run_clip_query_planner,
)
from rule_proof.agents.clip_verdict import (
    VerdictModelConfig,
    build_clip_verdict_agent,
    run_clip_verdict,
)
from rule_proof.agents.models import ClipFacts, ClipRuleQueries, ClipVerdict
from rule_proof.agents.runtime import build_chat_model
from rule_proof.retrieval.multi_query import retrieve_rule_chunks
from rule_proof.retrieval.query import DEFAULT_CANDIDATE_LIMIT, DEFAULT_NEIGHBOR_HITS, SearchHit
from rule_proof.services.storage import DEFAULT_DB_PATH
from rule_proof.settings import Settings


@dataclass(frozen=True, slots=True)
class ClipReviewAgents:
    """Agents used by the clip-review workflow.

    Attributes:
        observer: Agent 1; extracts visible clip facts.
        query_planner: Agent 2; proposes rulebook search queries.
        verdict: Agent 3; produces the structured penalty verdict.
    """

    observer: Agent
    query_planner: Agent
    verdict: Agent


@dataclass(frozen=True, slots=True)
class ClipReviewContext:
    """Shared configuration and frames passed through workflow steps.

    Attributes:
        agents: Cached Agno agents for the three workflow stages.
        frames: Frame image paths in chronological order.
        fps: Extraction rate used to compute frame timestamps.
        db_path: LanceDB directory.
        limit: Number of merged rulebook chunks to keep.
        candidate_limit: Hybrid-search candidates per planned query.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.
    """

    agents: ClipReviewAgents
    frames: list[Path]
    fps: float
    db_path: Path
    limit: int
    candidate_limit: int
    neighbor_hits: int


@lru_cache(maxsize=8)
def _build_clip_review_agents(
    api_key: str,
    base_url: str,
    observer_model: str,
    query_model: str,
    verdict_model: str,
) -> ClipReviewAgents:
    """Build and cache the three clip-review agents for a model configuration.

    Args:
        api_key: API key for the OpenAI-compatible endpoint.
        base_url: Base URL for the OpenAI-compatible endpoint.
        observer_model: Model slug used by the observer agent.
        query_model: Model slug used by the query planner agent.
        verdict_model: Model slug used by the verdict agent.

    Returns:
        Cached agents for the clip-review workflow.
    """
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr(api_key),
        llm_base_url=base_url,
        llm_model=observer_model,
        llm_query_model=query_model,
        llm_verdict_model=verdict_model,
    )
    return ClipReviewAgents(
        observer=build_clip_observer_agent(
            build_chat_model(ObserverModelConfig(model=observer_model), settings)
        ),
        query_planner=build_clip_query_planner_agent(
            build_chat_model(QueryPlannerModelConfig(model=query_model), settings)
        ),
        verdict=build_clip_verdict_agent(
            build_chat_model(VerdictModelConfig(model=verdict_model), settings)
        ),
    )


def _get_context(step_input: StepInput) -> ClipReviewContext:
    """Read the clip-review context from workflow additional data.

    Args:
        step_input: Input passed to the current workflow step.

    Returns:
        Clip-review context shared across workflow steps.

    Raises:
        RuntimeError: If context is missing or has an invalid type.
    """
    if not step_input.additional_data or "clip_review" not in step_input.additional_data:
        raise RuntimeError("Clip review context missing from workflow input")
    context = step_input.additional_data["clip_review"]
    if not isinstance(context, ClipReviewContext):
        raise RuntimeError("Clip review context has invalid type")
    return context


def _get_question(step_input: StepInput) -> str:
    """Read and validate the original workflow question.

    Args:
        step_input: Input passed to the current workflow step.

    Returns:
        Non-empty user question.

    Raises:
        RuntimeError: If the workflow input is missing or blank.
    """
    if not isinstance(step_input.input, str) or not step_input.input.strip():
        raise RuntimeError("Clip review question missing from workflow input")
    return step_input.input


def _observe_step(step_input: StepInput) -> StepOutput:
    """Extract visible clip facts with the observer agent.

    Args:
        step_input: Input passed to the workflow step.

    Returns:
        Step output containing structured clip facts.
    """
    context = _get_context(step_input)
    observed = run_clip_observer(context.agents.observer, context.frames, fps=context.fps)
    return StepOutput(content=observed)


def _plan_step(step_input: StepInput) -> StepOutput:
    """Plan rulebook queries from the observed facts and question.

    Args:
        step_input: Input passed to the workflow step.

    Returns:
        Step output containing proposed rulebook queries.

    Raises:
        RuntimeError: If observed facts are invalid.
    """
    context = _get_context(step_input)
    observed = step_input.previous_step_content
    if not isinstance(observed, ClipFacts):
        raise RuntimeError("Observed clip facts are invalid")
    queries = run_clip_query_planner(
        context.agents.query_planner,
        observed.facts,
        _get_question(step_input),
    )
    return StepOutput(content=ClipRuleQueries(queries=queries))


def _retrieve_step(step_input: StepInput) -> StepOutput:
    """Retrieve, merge, and expand rulebook chunks for the planned queries.

    Args:
        step_input: Input passed to the workflow step.

    Returns:
        Step output containing retrieved rulebook chunks.

    Raises:
        RuntimeError: If planned queries are invalid.
        NoRulebookResultsError: If no rulebook chunks are found.
    """
    context = _get_context(step_input)
    plan = step_input.previous_step_content
    if not isinstance(plan, ClipRuleQueries):
        raise RuntimeError("Planned rule queries are invalid")
    hits = retrieve_rule_chunks(
        plan.queries,
        db_path=context.db_path,
        limit=context.limit,
        candidate_limit=context.candidate_limit,
        neighbor_hits=context.neighbor_hits,
    )
    return StepOutput(content=hits)


def _verdict_step(step_input: StepInput) -> StepOutput:
    """Decide the penalty verdict from facts and retrieved rulebook context.

    Args:
        step_input: Input passed to the workflow step.

    Returns:
        Step output containing the structured clip verdict.

    Raises:
        RuntimeError: If observed facts or retrieved hits are invalid.
    """
    context = _get_context(step_input)
    observed = step_input.get_step_content("observe_clip")
    if not isinstance(observed, ClipFacts):
        raise RuntimeError("Observed clip facts are invalid")
    hits = step_input.previous_step_content
    if not isinstance(hits, list) or not all(isinstance(hit, SearchHit) for hit in hits):
        raise RuntimeError("Rule retrieval step returned invalid hits")
    verdict = run_clip_verdict(
        context.agents.verdict,
        observed.facts,
        _get_question(step_input),
        hits,
    )
    return StepOutput(content=verdict)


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
    if config.llm_api_key is None or not config.llm_api_key.get_secret_value():
        raise ValueError("Set LLM_API_KEY to use the LLM.")
    observer_model = config.llm_model or ""
    query_model = config.llm_query_model or observer_model
    verdict_model = config.llm_verdict_model or observer_model
    agents = _build_clip_review_agents(
        config.llm_api_key.get_secret_value(),
        config.llm_base_url,
        observer_model,
        query_model,
        verdict_model,
    )
    context = ClipReviewContext(
        agents=agents,
        frames=frames,
        fps=fps,
        db_path=db_path,
        limit=limit,
        candidate_limit=candidate_limit,
        neighbor_hits=neighbor_hits,
    )
    workflow = Workflow(
        name="clip_review",
        steps=[
            Step(name="observe_clip", executor=_observe_step),
            Step(name="plan_queries", executor=_plan_step),
            Step(name="retrieve_rules", executor=_retrieve_step),
            Step(name="decide_verdict", executor=_verdict_step),
        ],
        telemetry=False,
    )
    result = workflow.run(
        input=question,
        additional_data={"clip_review": context},
    )
    if not isinstance(result.content, ClipVerdict):
        raise RuntimeError("Clip verdict workflow returned invalid output")
    return result.content
