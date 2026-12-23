from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rule_proof.agents.rulebook_answer import build_rulebook_answer_agent
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit
from rule_proof.services.llm import ChatModelService
from rule_proof.services.rulebook_answer import RulebookAnswerService
from rule_proof.settings import DEFAULT_LLM_BASE_URL, LLMSettings, Settings


def _hit(
    chunk_id: str = "chunk-1",
    *,
    page_start: int = 4,
    page_end: int = 5,
    text: str = "rule text",
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id="doc",
        chunk_index=0,
        page_start=page_start,
        page_end=page_end,
        source_file="doc.pdf",
        text=text,
        relevance_score=0.5,
    )


def test_format_context_includes_source_pages_and_chunk_id() -> None:
    context = format_context([_hit()])

    assert "[doc.pdf pp. 4-5 | chunk-1]" in context
    assert "rule text" in context


def test_build_rulebook_answer_agent_configures_agno_agent() -> None:
    settings = LLMSettings(
        _env_file=None,
        api_key=SecretStr("key"),
        model="test/model",
    )
    model = ChatModelService(settings).build("test/model")

    agent = build_rulebook_answer_agent(model)

    assert agent.name == "rulebook_answer"
    assert agent.model is model


def test_rulebook_answer_service_runs_agno_agent_with_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_run(self: object, *, input: str, **kwargs: object) -> SimpleNamespace:
        calls.append(input)
        return SimpleNamespace(content="A facemask foul is ... [doc.pdf p. 4]")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    settings = Settings(
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="test/model")
    )

    answer = RulebookAnswerService(settings).answer("What is a facemask foul?", [_hit()])

    assert answer == "A facemask foul is ... [doc.pdf p. 4]"
    assert "[doc.pdf pp. 4-5 | chunk-1]" in calls[0]
    assert "Question: What is a facemask foul?" in calls[0]


def test_rulebook_answer_service_reuses_agent_and_client(monkeypatch: pytest.MonkeyPatch) -> None:
    model_ids: list[int] = []

    def fake_run(self: object, *, input: str, **kwargs: object) -> SimpleNamespace:
        model_ids.append(id(self.model))
        return SimpleNamespace(content="answer")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    settings = Settings(
        llm=LLMSettings(
            _env_file=None,
            api_key=SecretStr("qa-cache-key"),
            model="test/qa-cache-model",
            base_url="https://example.test/v1",
        )
    )
    service = RulebookAnswerService(settings)

    service.answer("first?", [_hit()])
    service.answer("second?", [_hit()])

    assert model_ids[0] == model_ids[1]


def test_rulebook_answer_service_requires_context() -> None:
    settings = Settings(
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="test/model")
    )

    with pytest.raises(ValueError, match="No context chunks"):
        RulebookAnswerService(settings).answer("question", [])


def test_rulebook_answer_service_rejects_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agno.agent.Agent.run",
        lambda self, *, input, **kwargs: SimpleNamespace(content=" "),
    )
    settings = Settings(
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="test/model")
    )

    with pytest.raises(RuntimeError, match="empty response"):
        RulebookAnswerService(settings).answer("question", [_hit()])


def test_settings_defaults_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None, llm=LLMSettings(_env_file=None))

    assert settings.llm.base_url == DEFAULT_LLM_BASE_URL
