from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rule_proof.agents.qa import answer_question, build_qa_agent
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


def test_build_qa_agent_configures_agno_agent() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="test/model",
    )
    model = build_chat_model("test/model", settings)

    agent = build_qa_agent(model)

    assert agent.name == "rulebook_qa"
    assert agent.model is model


def test_answer_question_runs_agno_agent_with_context(monkeypatch: pytest.MonkeyPatch) -> None:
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

    answer = answer_question("What is a facemask foul?", [_hit()], settings=settings)

    assert answer == "A facemask foul is ... [doc.pdf p. 4]"
    assert "[doc.pdf pp. 4-5 | chunk-1]" in calls[0]
    assert "Question: What is a facemask foul?" in calls[0]


def test_answer_question_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        answer_question("question", [])


def test_answer_question_rejects_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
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
        answer_question("question", [_hit()], settings=settings)


def test_settings_defaults_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
