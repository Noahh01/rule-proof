from pathlib import Path
from typing import Self, cast

from agno.run import RunContext
from agno.workflow import Step, StepInput, StepOutput, Workflow
from pydantic import BaseModel, Field, field_validator, model_validator

from rule_proof.agents.clip_observer import (
    build_clip_observer_agent,
    build_clip_observer_message,
)
from rule_proof.agents.clip_query_planner import build_clip_query_planner_agent
from rule_proof.agents.clip_verdict import (
    build_clip_verdict_agent,
    build_clip_verdict_prompt,
)
from rule_proof.agents.models import (
    ClipEvidenceFrame,
    ClipFacts,
    ClipReviewResult,
    ClipRuleQueries,
    ClipVerdict,
)
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.services.video_processor import jpeg_data_url, select_major_frames
from rule_proof.settings import LLMSettings, RetrievalSettings, VideoSettings

_THUMBNAIL_MAX_WIDTH = 480
_FRAMES_SESSION_KEY = "clip_review_frames"


class ClipReviewInput(BaseModel):
    """Input contract for the clip-review workflow.

    Attributes:
        question: Question to answer about the clip.
        clip_path: Path to the clip that the workflow should sample.
        start_seconds: Start of the selected clip window in seconds.
        end_seconds: Optional end of the selected clip window in seconds.
    """

    question: str
    clip_path: Path
    start_seconds: float = Field(default=0.0, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)

    @field_validator("question")
    @classmethod
    def _require_question(cls, value: str) -> str:
        """Strip and validate the non-empty clip question."""
        question = value.strip()
        if not question:
            raise ValueError("question must not be empty")
        return question

    @model_validator(mode="after")
    def _validate_window(self) -> Self:
        """Validate that the clip window has a positive duration."""
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class ClipReviewService:
    """Runs the three-agent clip-review workflow from application settings."""

    def __init__(
        self,
        llm: LLMSettings,
        retrieval: RetrievalSettings,
        video: VideoSettings,
        *,
        retrieval_service: RetrievalService | None = None,
    ) -> None:
        """Initialize the workflow and its agents.

        Args:
            llm: LLM endpoint and model settings.
            retrieval: Local rulebook retrieval settings.
            video: Frame extraction settings.
            retrieval_service: Optional shared retrieval service to reuse.
        """
        models = ChatModelService(llm)
        observer = llm.clip_observer
        query_planner = llm.clip_query_planner
        verdict = llm.clip_verdict
        self._video = video
        self._observer = build_clip_observer_agent(
            models.build(
                observer.model,
                temperature=observer.temperature,
                timeout_seconds=observer.timeout_seconds,
                reasoning=observer.reasoning,
            )
        )
        self._query_planner = build_clip_query_planner_agent(
            models.build(
                query_planner.model,
                temperature=query_planner.temperature,
                timeout_seconds=query_planner.timeout_seconds,
                reasoning=query_planner.reasoning,
            )
        )
        self._verdict = build_clip_verdict_agent(
            models.build(
                verdict.model,
                temperature=verdict.temperature,
                timeout_seconds=verdict.timeout_seconds,
                reasoning=verdict.reasoning,
            )
        )
        self._retrieval = retrieval_service or RetrievalService(retrieval)
        self._workflow = self._build_workflow()

    @property
    def workflow(self) -> Workflow:
        """Return the reusable AgentOS-compatible clip-review workflow."""
        return self._workflow

    def warm(self) -> None:
        """Load local retrieval models before serving requests."""
        self._retrieval.warm()

    def _build_workflow(self) -> Workflow:
        """Build the workflow graph that powers both direct and AgentOS runs."""

        def prepare_observer_input(
            step_input: StepInput,
            run_context: RunContext,
        ) -> StepOutput:
            """Select frames from the clip and format the observer message."""
            review = self._clip_input(step_input)
            frames = select_major_frames(
                review.clip_path,
                self._video,
                start_seconds=review.start_seconds,
                end_seconds=review.end_seconds,
            )
            if run_context.session_state is None:
                run_context.session_state = {}
            run_context.session_state[_FRAMES_SESSION_KEY] = [
                {
                    "timestamp": frame.timestamp,
                    "data_url": jpeg_data_url(frame.jpeg, max_width=_THUMBNAIL_MAX_WIDTH),
                }
                for frame in frames
            ]
            return StepOutput(content=build_clip_observer_message(frames))

        def prepare_plan_input(step_input: StepInput) -> StepOutput:
            """Format observed facts and the user question for the query planner."""
            observed = cast(ClipFacts, step_input.get_step_content("observe_clip"))
            review = self._clip_input(step_input)
            return StepOutput(
                content=f"CLIP FACTS:\n{observed.facts}\n\nUSER QUESTION:\n{review.question}"
            )

        def retrieve(step_input: StepInput) -> StepOutput:
            """Retrieve rulebook context and build the verdict prompt."""
            observed = cast(ClipFacts, step_input.get_step_content("observe_clip"))
            plan_output = cast(ClipRuleQueries, step_input.previous_step_content)
            review = self._clip_input(step_input)
            hits = self._retrieval.retrieve(plan_output.queries)
            return StepOutput(
                content=build_clip_verdict_prompt(
                    observed.facts,
                    review.question,
                    hits,
                )
            )

        def package_result(step_input: StepInput, run_context: RunContext) -> StepOutput:
            """Combine the verdict with sampled frame previews for the client."""
            verdict = cast(ClipVerdict, step_input.previous_step_content)
            stored = (run_context.session_state or {}).get(_FRAMES_SESSION_KEY, [])
            frames = [
                ClipEvidenceFrame(
                    timestamp=float(frame["timestamp"]),
                    data_url=str(frame["data_url"]),
                )
                for frame in stored
            ]
            return StepOutput(content=ClipReviewResult(verdict=verdict, frames=frames))

        return Workflow(
            id="clip-review",
            name="clip_review",
            description=(
                "Review an NFL clip, retrieve rulebook context, and decide a cited verdict."
            ),
            input_schema=ClipReviewInput,
            steps=[
                Step(name="prepare_observer_input", executor=prepare_observer_input),
                Step(name="observe_clip", agent=self._observer),
                Step(name="prepare_plan_input", executor=prepare_plan_input),
                Step(name="plan_queries", agent=self._query_planner),
                Step(name="retrieve_rules", executor=retrieve),
                Step(name="decide_verdict", agent=self._verdict),
                Step(name="package_result", executor=package_result),
            ],
            telemetry=False,
        )

    @staticmethod
    def _clip_input(step_input: StepInput) -> ClipReviewInput:
        """Return the validated workflow input from a step."""
        if isinstance(step_input.input, ClipReviewInput):
            return step_input.input
        return ClipReviewInput.model_validate(step_input.input)

    def review(
        self,
        question: str,
        clip_path: Path,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
    ) -> ClipReviewResult:
        """Observe a clip, retrieve relevant rules, and decide a verdict.

        Args:
            question: User's question about the clip.
            clip_path: Path to the clip to analyze.
            start_seconds: Start of the selected clip window in seconds.
            end_seconds: Optional end of the selected clip window in seconds.

        Returns:
            Structured verdict with sampled evidence frames.
        """
        result = self._workflow.run(
            input=ClipReviewInput(
                question=question,
                clip_path=clip_path,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
            )
        )
        return cast(ClipReviewResult, result.content)
