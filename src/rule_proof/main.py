import logging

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


def _build_rule_agent(settings: Settings) -> tuple[Agent, RetrievalService]:
    """Build the rule expert agent and the retrieval service it searches."""
    retrieval = RetrievalService(settings.retrieval)
    model = ChatModelService(settings.llm).build(settings.llm.require_model())
    agent = build_rule_expert_agent(
        model,
        retrieval=retrieval,
        db=InMemoryDb(),
    )
    return agent, retrieval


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
    resolved_clip = clip_service or ClipReviewService(
        llm=resolved.llm,
        retrieval=resolved.retrieval,
        video=resolved.video,
    )
    resolved_rule = rule_agent
    if resolved_rule is None:
        resolved_rule, _ = _build_rule_agent(resolved)
    return AgentOS(
        id="rule-proof",
        name="rule-proof",
        description="Rulebook-grounded NFL clip review and rulebook chat.",
        version=__version__,
        agents=[resolved_rule],
        workflows=[resolved_clip.workflow],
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
    """Ingest the rulebook if needed and serve the AgentOS API."""
    settings = Settings()
    ingested = ensure_rulebook_ingested(settings.retrieval, settings.ingest)
    if ingested:
        logger.info(
            "Ingested %d rulebook chunks into %s",
            ingested,
            settings.retrieval.db_path,
        )
    clip_service = ClipReviewService(
        llm=settings.llm,
        retrieval=settings.retrieval,
        video=settings.video,
    )
    rule_agent, rule_retrieval = _build_rule_agent(settings)
    clip_service.warm()
    rule_retrieval.warm()
    uvicorn.run(
        create_app(settings, clip_service=clip_service, rule_agent=rule_agent),
        host=settings.agentos.host,
        port=settings.agentos.port,
    )


if __name__ == "__main__":
    main()
