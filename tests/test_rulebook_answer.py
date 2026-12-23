from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rule_proof.agents.rulebook_answer import (
    RulebookAnswerModelConfig,
    answer_rulebook_question,
    build_rulebook_answer_agent,
)
from rule_proof.agents.runtime import build_chat_model
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import DEFAULT_LLM_BASE_URL, Settings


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
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="test/model",
    )
    model = build_chat_model(RulebookAnswerModelConfig(model="test/model"), settings)

    agent = build_rulebook_answer_agent(model)

    assert agent.name == "rulebook_answer"
    assert agent.model is model


def test_answer_rulebook_question_runs_agno_agent_with_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_run(self: object, *, input: str, **kwargs: object) -> SimpleNamespace:
        calls.append(input)
        return SimpleNamespace(content="A facemask foul is ... [doc.pdf p. 4]")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="test/model",
    )

    answer = answer_rulebook_question("What is a facemask foul?", [_hit()], settings=settings)

    assert answer == "A facemask foul is ... [doc.pdf p. 4]"
    assert "[doc.pdf pp. 4-5 | chunk-1]" in calls[0]
    assert "Question: What is a facemask foul?" in calls[0]


def test_answer_rulebook_question_reuses_agent_and_client(monkeypatch: pytest.MonkeyPatch) -> None:
    model_ids: list[int] = []

    def fake_run(self: object, *, input: str, **kwargs: object) -> SimpleNamespace:
        model_ids.append(id(self.model))
        return SimpleNamespace(content="answer")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("qa-cache-key"),
        llm_model="test/qa-cache-model",
        llm_base_url="https://example.test/v1",
    )

    answer_rulebook_question("first?", [_hit()], settings=settings)
    answer_rulebook_question("second?", [_hit()], settings=settings)

    assert model_ids[0] == model_ids[1]


def test_answer_rulebook_question_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        answer_rulebook_question("question", [])


def test_answer_rulebook_question_rejects_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "agno.agent.Agent.run",
        lambda self, *, input, **kwargs: SimpleNamespace(content=" "),
    )
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="test/model",
    )

    with pytest.raises(RuntimeError, match="empty response"):
        answer_rulebook_question("question", [_hit()], settings=settings)


def test_settings_defaults_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
