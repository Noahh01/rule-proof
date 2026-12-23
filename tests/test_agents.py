from pathlib import Path
from types import SimpleNamespace

import pytest
from agno.models.message import Message
from pydantic import SecretStr, ValidationError

from rule_proof.agents.clip_observer import (
    CLIP_OBSERVER_QUESTION,
    ObserverModelConfig,
    build_clip_observer_message,
    run_clip_observer,
)
from rule_proof.agents.clip_query_planner import (
    QueryPlannerModelConfig,
    run_clip_query_planner,
)
from rule_proof.agents.clip_verdict import VerdictModelConfig, run_clip_verdict
from rule_proof.agents.models import ClipFacts, ClipRuleQueries, ClipVerdict
from rule_proof.agents.runtime import build_chat_model
from rule_proof.retrieval.multi_query import (
    NoRulebookResultsError,
    merge_query_hits,
    retrieve_rule_chunks,
)
from rule_proof.retrieval.query import SearchHit
from rule_proof.settings import Settings
from rule_proof.workflows.clip_review import review_clip


def _hit(chunk_id: str = "chunk-1", page: int = 33, score: float = 0.5) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id="doc",
        chunk_index=0,
        page_start=page,
        page_end=page,
        source_file="doc.pdf",
        text="rule text",
        relevance_score=score,
    )


class _FakeAgent:
    def __init__(self, content: object) -> None:
        self.content = content
        self.inputs: list[object] = []

    def run(self, *, input: object, **kwargs: object) -> SimpleNamespace:
        self.inputs.append(input)
        return SimpleNamespace(content=self.content)


def test_build_observer_message_includes_timestamped_frames(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    second = tmp_path / "frame_000002.jpg"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    message = build_clip_observer_message([first, second], fps=5)

    assert isinstance(message, Message)
    assert message.role == "user"
    content = message.content
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "[0.0s]"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,YQ=="},
    }
    assert content[2] == {"type": "text", "text": "[0.2s]"}
    assert content[-1] == {"type": "text", "text": CLIP_OBSERVER_QUESTION}


def test_run_clip_observer_uses_agno_agent_and_parses_facts(tmp_path: Path) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    agent = _FakeAgent(ClipFacts(facts="Defender hits receiver before ball arrives."))

    observed = run_clip_observer(agent, [frame], fps=5)  # type: ignore[arg-type]

    assert observed.facts == "Defender hits receiver before ball arrives."
    assert isinstance(agent.inputs[0], Message)


def test_run_clip_observer_rejects_empty_facts(tmp_path: Path) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")

    with pytest.raises(RuntimeError, match="empty clip facts"):
        run_clip_observer(_FakeAgent(ClipFacts(facts="  ")), [frame], fps=5)  # type: ignore[arg-type]


def test_clip_rule_queries_rejects_more_than_three_queries() -> None:
    with pytest.raises(ValidationError):
        ClipRuleQueries(queries=["one", "two", "three", "four"])


def test_run_clip_query_planner_rejects_more_than_three_queries() -> None:
    agent = _FakeAgent({"queries": ["one", "two", "three", "four"]})

    with pytest.raises(RuntimeError, match="invalid rule queries"):
        run_clip_query_planner(
            agent,  # type: ignore[arg-type]
            "Defender hits receiver before ball arrives.",
            "Is this a penalty?",
        )


def test_run_clip_query_planner_returns_cleaned_queries() -> None:
    agent = _FakeAgent(
        ClipRuleQueries(
            queries=[
                " defensive pass interference ",
                "helmet contact defenseless receiver",
                "defensive pass interference",
            ]
        )
    )

    queries = run_clip_query_planner(
        agent,  # type: ignore[arg-type]
        "Defender hits receiver before ball arrives.",
        "Is this a penalty?",
    )

    assert queries == [
        "defensive pass interference",
        "helmet contact defenseless receiver",
    ]
    assert "CLIP FACTS:\nDefender hits receiver before ball arrives." in agent.inputs[0]  # type: ignore[operator]


def test_run_clip_query_planner_rejects_empty_queries() -> None:
    with pytest.raises(RuntimeError, match="no rule queries"):
        run_clip_query_planner(
            _FakeAgent(ClipRuleQueries(queries=["  "])),  # type: ignore[arg-type]
            "facts",
            "question",
        )


def test_run_clip_verdict_uses_context_and_parses_verdict() -> None:
    agent = _FakeAgent(
        ClipVerdict(verdict="Penalty", reason="Contact before ball [doc.pdf p. 33].")
    )

    verdict = run_clip_verdict(agent, "facts", "question", [_hit()])  # type: ignore[arg-type]

    assert verdict.verdict == "Penalty"
    prompt = agent.inputs[0]
    assert isinstance(prompt, str)
    assert "CLIP FACTS:\nfacts" in prompt
    assert "[doc.pdf p. 33 | chunk-1]" in prompt
    assert "USER QUESTION:\nquestion" in prompt


def test_run_clip_verdict_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        run_clip_verdict(_FakeAgent(None), "facts", "question", [])  # type: ignore[arg-type]


def test_build_chat_model_uses_settings_and_sampling() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="z-ai/glm-5.3-flash",
        llm_base_url="https://openrouter.ai/api/v1",
    )

    model = build_chat_model(
        ObserverModelConfig(model="z-ai/glm-5.3-flash"),
        settings,
    )

    assert model.id == "z-ai/glm-5.3-flash"
    assert model.base_url == "https://openrouter.ai/api/v1"
    assert model.temperature == 0.5
    assert model.top_p == 0.95
    assert model.extra_body == {"reasoning_effort": "low"}


def test_build_chat_model_sets_low_reasoning_for_nemotron() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="nvidia/nemotron-3.5-super-vl:free",
        llm_base_url="https://openrouter.ai/api/v1",
    )

    model = build_chat_model(
        QueryPlannerModelConfig(model="nvidia/nemotron-3.5-super-vl:free"),
        settings,
    )

    assert model.temperature == 0.6
    assert model.top_p == 0.95
    assert model.extra_body == {"reasoning_effort": "low"}


def test_verdict_model_config_uses_low_reasoning() -> None:
    config = VerdictModelConfig(model="nvidia/nemotron-3.5-super-vl:free")

    assert config.temperature == 0.6
    assert config.extra_body == {"reasoning_effort": "low"}


def test_build_chat_model_reuses_client_per_config() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("shared-key"),
        llm_model="test/shared-model",
        llm_base_url="https://example.test/v1",
    )
    config = ObserverModelConfig(model="test/shared-model")

    first = build_chat_model(config, settings)
    second = build_chat_model(config, settings)

    assert first is second
    assert first.get_client() is second.get_client()


def test_build_chat_model_requires_api_key() -> None:
    settings = Settings(_env_file=None, llm_api_key=None, llm_model="model")

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        build_chat_model(ObserverModelConfig(model="model"), settings)


def test_run_clip_verdict_rejects_invalid_output() -> None:
    with pytest.raises(RuntimeError, match="invalid clip verdict"):
        run_clip_verdict(_FakeAgent(None), "facts", "question", [_hit()])  # type: ignore[arg-type]


def test_merge_query_hits_fuses_ranks_and_deduplicates() -> None:
    first = [_hit("a", score=0.9), _hit("b", score=0.8)]
    second = [_hit("b", score=0.7), _hit("c", score=0.6)]

    merged = merge_query_hits([first, second])

    assert [hit.chunk_id for hit in merged] == ["b", "a", "c"]


def test_retrieve_rule_chunks_queries_each_and_expands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_query_chunks(query: str, **kwargs: object) -> list[SearchHit]:
        calls.append(query)
        return [_hit(f"hit-{len(calls)}", page=33)]

    monkeypatch.setattr("rule_proof.retrieval.multi_query.query_chunks", fake_query_chunks)
    monkeypatch.setattr(
        "rule_proof.retrieval.multi_query.expand_neighbors",
        lambda db_path, hits, **kwargs: hits,
    )

    hits = retrieve_rule_chunks(["query one", "query two"])

    assert calls == ["query one", "query two"]
    assert [hit.chunk_id for hit in hits] == ["hit-1", "hit-2"]


def test_retrieve_rule_chunks_raises_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("rule_proof.retrieval.multi_query.query_chunks", lambda *a, **k: [])

    with pytest.raises(NoRulebookResultsError):
        retrieve_rule_chunks(["query"])


def test_review_clip_runs_agno_workflow_with_model_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model="observer/model",
        llm_query_model="query/model",
        llm_verdict_model="verdict/model",
    )
    calls: list[tuple[str, str]] = []

    def fake_run(self: object, *, input: object, **kwargs: object) -> SimpleNamespace:
        name = getattr(self, "name", "")
        model = getattr(getattr(self, "model", None), "id", "")
        calls.append((name, model))
        if name == "clip_observer":
            return SimpleNamespace(content=ClipFacts(facts="facts"))
        if name == "clip_query_planner":
            return SimpleNamespace(content=ClipRuleQueries(queries=["query"]))
        if name == "clip_verdict":
            return SimpleNamespace(content=ClipVerdict(verdict="Penalty", reason="reason"))
        raise AssertionError(f"unexpected agent: {name}")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    monkeypatch.setattr(
        "rule_proof.workflows.clip_review.retrieve_rule_chunks",
        lambda queries, **kwargs: [_hit()],
    )

    verdict = review_clip("question", [frame], fps=5, settings=settings)

    assert verdict == ClipVerdict(verdict="Penalty", reason="reason")
    assert calls == [
        ("clip_observer", "observer/model"),
        ("clip_query_planner", "query/model"),
        ("clip_verdict", "verdict/model"),
    ]
