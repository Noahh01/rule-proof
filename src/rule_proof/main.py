import logging

import uvicorn
from agno.os import AgentOS
from fastapi import FastAPI

from rule_proof import __version__
from rule_proof.ingest.pipeline import ensure_rulebook_ingested
from rule_proof.settings import Settings
from rule_proof.workflows import ClipReviewService

logger = logging.getLogger(__name__)


def build_agent_os(
    settings: Settings | None = None,
    *,
    service: ClipReviewService | None = None,
) -> AgentOS:
    """Build an AgentOS instance exposing only the clip-review workflow.

    Args:
        settings: Optional application settings; loaded from the environment
            when omitted.
        service: Optional prebuilt clip-review service to expose.

    Returns:
        Configured AgentOS instance with the clip-review workflow registered.
    """
    resolved = settings or Settings()
    resolved_service = service or ClipReviewService(
        llm=resolved.llm,
        retrieval=resolved.retrieval,
        video=resolved.video,
    )
    return AgentOS(
        id="rule-proof",
        name="rule-proof",
        description="Rulebook-grounded NFL clip review with cited verdicts.",
        version=__version__,
        workflows=[resolved_service.workflow],
        telemetry=False,
    )


def create_app(
    settings: Settings | None = None,
    *,
    service: ClipReviewService | None = None,
) -> FastAPI:
    """Build the AgentOS FastAPI app that serves the clip-review workflow.

    Args:
        settings: Optional application settings; loaded from the environment
            when omitted.
        service: Optional prebuilt clip-review service to expose.

    Returns:
        FastAPI application exposing the AgentOS workflow routes.
    """
    return build_agent_os(settings, service=service).get_app()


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
    service = ClipReviewService(
        llm=settings.llm,
        retrieval=settings.retrieval,
        video=settings.video,
    )
    service.warm()
    uvicorn.run(
        create_app(settings, service=service),
        host=settings.agentos.host,
        port=settings.agentos.port,
    )


if __name__ == "__main__":
    main()
