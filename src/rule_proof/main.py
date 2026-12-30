import logging
import subprocess
import sys
from pathlib import Path

import uvicorn
from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.os import AgentOS
from fastapi import FastAPI

from rule_proof import __version__
from rule_proof.agents.rule_expert import build_rule_expert_agent
from rule_proof.ingest.pipeline import ensure_rulebook_ingested
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.settings import Settings
from rule_proof.workflows import ClipReviewService

logger = logging.getLogger(__name__)
UI_APP_PATH = Path(__file__).parent / "ui" / "app.py"


def _build_rule_agent(settings: Settings, retrieval: RetrievalService) -> Agent:
    """Build the rule expert agent backed by a retrieval service."""
    expert = settings.llm.rule_expert
    model = ChatModelService(settings.llm).build(
        expert.model,
        temperature=expert.temperature,
        timeout_seconds=expert.timeout_seconds,
        reasoning=expert.reasoning,
    )
    return build_rule_expert_agent(
        model,
        retrieval=retrieval,
        db=InMemoryDb(),
    )


def build_agent_os(
    settings: Settings | None = None,
    *,
    clip_service: ClipReviewService | None = None,
    rule_agent: Agent | None = None,
) -> AgentOS:
    """Build an AgentOS instance exposing clip review and rulebook chat.

    Args:
        settings: Optional application settings; loaded from the environment
            when omitted.
        clip_service: Optional prebuilt clip-review service to expose.
        rule_agent: Optional prebuilt rule-expert agent to expose.

    Returns:
        Configured AgentOS instance with the workflow and agent registered.
    """
    resolved = settings or Settings()
    if clip_service is None or rule_agent is None:
        retrieval = RetrievalService(resolved.retrieval)
        clip_service = clip_service or ClipReviewService(
            llm=resolved.llm,
            retrieval=resolved.retrieval,
            video=resolved.video,
            retrieval_service=retrieval,
        )
        rule_agent = rule_agent or _build_rule_agent(resolved, retrieval)
    return AgentOS(
        id="rule-proof",
        name="rule-proof",
        description="Rulebook-grounded NFL clip review and rulebook chat.",
        version=__version__,
        agents=[rule_agent],
        workflows=[clip_service.workflow],
        telemetry=False,
    )


def create_app(
    settings: Settings | None = None,
    *,
    clip_service: ClipReviewService | None = None,
    rule_agent: Agent | None = None,
) -> FastAPI:
    """Build the AgentOS FastAPI app that serves clip review and rulebook chat.

    Args:
        settings: Optional application settings; loaded from the environment
            when omitted.
        clip_service: Optional prebuilt clip-review service to expose.
        rule_agent: Optional prebuilt rule-expert agent to expose.

    Returns:
        FastAPI application exposing the AgentOS routes.
    """
    return build_agent_os(
        settings,
        clip_service=clip_service,
        rule_agent=rule_agent,
    ).get_app()


def main() -> None:
    """Ingest the rulebook if needed, serve the AgentOS API, and launch the UI."""
    settings = Settings()
    ingested = ensure_rulebook_ingested(settings.retrieval, settings.ingest)
    if ingested:
        logger.info(
            "Ingested %d rulebook chunks into %s",
            ingested,
            settings.retrieval.db_path,
        )
    retrieval = RetrievalService(settings.retrieval)
    clip_service = ClipReviewService(
        llm=settings.llm,
        retrieval=settings.retrieval,
        video=settings.video,
        retrieval_service=retrieval,
    )
    rule_agent = _build_rule_agent(settings, retrieval)
    clip_service.warm()
    app = create_app(settings, clip_service=clip_service, rule_agent=rule_agent)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(UI_APP_PATH)])
    try:
        uvicorn.run(app, port=settings.agentos.port)
    finally:
        ui.terminate()
        try:
            ui.wait(timeout=10)
        except subprocess.TimeoutExpired:
            ui.kill()
            ui.wait()


if __name__ == "__main__":
    main()
