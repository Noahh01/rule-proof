from agno.workflow import Step, StepInput, StepOutput, Workflow

from rule_proof.agents.clip_observer import (
    build_clip_observer_agent,
    build_clip_observer_message,
)
from rule_proof.agents.clip_query_planner import build_clip_query_planner_agent
from rule_proof.agents.clip_verdict import (
    build_clip_verdict_agent,
    build_clip_verdict_prompt,
)
from rule_proof.agents.models import ClipFacts, ClipRuleQueries, ClipVerdict
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.services.video_processor import SelectedFrame
from rule_proof.settings import Settings


class ClipReviewService:
    """Runs the three-agent clip-review workflow from application settings."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the workflow and its agents.

        Args:
            settings: Application settings for LLM, retrieval, and video.
        """
        models = ChatModelService(settings.llm)
        observer_model = settings.llm.model or ""
        query_model = settings.llm.query_model or observer_model
        verdict_model = settings.llm.verdict_model or observer_model
        self._settings = settings
        self._observer = build_clip_observer_agent(models.build(observer_model))
        self._query_planner = build_clip_query_planner_agent(
            models.build(query_model, temperature=settings.llm.query_temperature)
        )
        self._verdict = build_clip_verdict_agent(
            models.build(verdict_model, temperature=settings.llm.verdict_temperature)
        )
        self._retrieval = RetrievalService(settings.retrieval)

    def review(self, question: str, frames: list[SelectedFrame]) -> ClipVerdict:
        """Observe a clip, retrieve relevant rules, and decide a verdict.

        Args:
            question: User's question about the clip.
            frames: Selected evidence frames in chronological order.

        Returns:
            Structured penalty verdict and supporting reason.

        Raises:
            RuntimeError: If a workflow step returns invalid output.
        """

        def prepare_plan_input(step_input: StepInput) -> StepOutput:
            """Format observed facts and the user question for the query planner."""
            observed = step_input.get_step_content("observe_clip")
            if not isinstance(observed, ClipFacts):
                raise RuntimeError("Observed clip facts are invalid")
            return StepOutput(
                content=f"CLIP FACTS:\n{observed.facts}\n\nUSER QUESTION:\n{question}"
            )

        def retrieve(step_input: StepInput) -> StepOutput:
            """Retrieve rulebook context and build the verdict prompt."""
            observed = step_input.get_step_content("observe_clip")
            if not isinstance(observed, ClipFacts):
                raise RuntimeError("Observed clip facts are invalid")
            plan_output = step_input.previous_step_content
            if not isinstance(plan_output, ClipRuleQueries):
                raise RuntimeError("Planned rule queries are invalid")
            hits = self._retrieval.retrieve(plan_output.queries)
            return StepOutput(content=build_clip_verdict_prompt(observed.facts, question, hits))

        workflow = Workflow(
            name="clip_review",
            steps=[
                Step(name="observe_clip", agent=self._observer),
                Step(name="prepare_plan_input", executor=prepare_plan_input),
                Step(name="plan_queries", agent=self._query_planner),
                Step(name="retrieve_rules", executor=retrieve),
                Step(name="decide_verdict", agent=self._verdict),
            ],
            telemetry=False,
        )
        input_message = build_clip_observer_message(
            frames,
            max_width=self._settings.video.observer_image_max_width,
        )
        result = workflow.run(input=input_message)
        if not isinstance(result.content, ClipVerdict):
            raise RuntimeError("Clip verdict workflow returned invalid output")
        return result.content
