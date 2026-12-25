from pathlib import Path
from types import SimpleNamespace

import pytest
from agno.models.message import Message
from pydantic import SecretStr, ValidationError

from rule_proof.agents.clip_observer import (
    CLIP_OBSERVER_QUESTION,
    build_clip_observer_message,
)
from rule_proof.agents.clip_verdict import build_clip_verdict_prompt
from rule_proof.agents.models import ClipFacts, ClipRuleQueries, ClipVerdict, FrameObservation
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.multi_query import merge_query_hits
from rule_proof.retrieval.query import SearchHit
from rule_proof.retrieval.service import NoRulebookResultsError, RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.services.video_processor import SelectedFrame
from rule_proof.settings import (
    DEFAULT_LLM_BASE_URL,
    LLMSettings,
    RetrievalSettings,
    Settings,
    VideoSettings,
)
from rule_proof.workflows.clip_review import ClipReviewService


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


def test_build_observer_message_includes_timestamped_frames(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    second = tmp_path / "frame_000002.jpg"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    message = build_clip_observer_message(
        [SelectedFrame(0, 0.0, first), SelectedFrame(1, 0.2, second)]
    )

    assert isinstance(message, Message)
    assert message.role == "user"
    content = message.content
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "[0.00s]"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,YQ=="},
    }
    assert content[2] == {"type": "text", "text": "[0.20s]"}
    assert content[-1] == {"type": "text", "text": CLIP_OBSERVER_QUESTION}


def test_build_observer_message_rejects_empty_frames() -> None:
    with pytest.raises(ValueError, match="No frames"):
        build_clip_observer_message([])


def test_frame_observation_rejects_empty_observation() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        FrameObservation(timestamp=0.0, observation="  ")


def test_clip_facts_rejects_non_chronological_frames() -> None:
    with pytest.raises(ValidationError, match="chronological order"):
        ClipFacts(
            frames=[
                FrameObservation(timestamp=1.0, observation="later"),
                FrameObservation(timestamp=0.5, observation="earlier"),
            ]
        )


def test_clip_facts_renders_timestamped_frames() -> None:
    facts = ClipFacts(
        frames=[
            FrameObservation(timestamp=0.0, observation="line up"),
            FrameObservation(timestamp=2.43, observation="snap"),
        ]
    )

    assert facts.render() == "[0.00s] line up\n[2.43s] snap"


def test_clip_rule_queries_rejects_more_than_three_queries() -> None:
    with pytest.raises(ValidationError):
        ClipRuleQueries(queries=["one", "two", "three", "four"])


def test_clip_rule_queries_normalizes_and_deduplicates_queries() -> None:
    plan = ClipRuleQueries(
        queries=[
            " defensive pass interference ",
            "helmet contact defenseless receiver",
            "defensive pass interference",
        ]
    )

    assert plan.queries == [
        "defensive pass interference",
        "helmet contact defenseless receiver",
    ]


def test_clip_rule_queries_rejects_empty_queries() -> None:
    with pytest.raises(ValidationError, match="at least one non-empty query"):
        ClipRuleQueries(queries=["  "])


def test_format_context_includes_source_pages_and_chunk_id() -> None:
    context = format_context([_hit()])

    assert "[doc.pdf p. 33 | chunk-1]" in context
    assert "rule text" in context


def test_build_clip_verdict_prompt_uses_context_and_question() -> None:
    prompt = build_clip_verdict_prompt("facts", "question", [_hit()])

    assert "CLIP FACTS:\nfacts" in prompt
    assert "[doc.pdf p. 33 | chunk-1]" in prompt
    assert "USER QUESTION:\nquestion" in prompt


def test_build_clip_verdict_prompt_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        build_clip_verdict_prompt("facts", "question", [])


def test_chat_model_service_uses_settings_and_sampling() -> None:
    settings = LLMSettings(
        _env_file=None,
        api_key=SecretStr("key"),
        model="z-ai/glm-5.3-flash",
        base_url="https://openrouter.ai/api/v1",
    )

    model = ChatModelService(settings).build("z-ai/glm-5.3-flash")

    assert model.id == "z-ai/glm-5.3-flash"
    assert model.base_url == "https://openrouter.ai/api/v1"
    assert model.temperature == 0.2
    assert model.top_p == 0.95
    assert model.extra_body == {"reasoning_effort": "low"}


def test_chat_model_service_applies_temperature_override() -> None:
    settings = LLMSettings(
        _env_file=None,
        api_key=SecretStr("key"),
        model="test/model",
        base_url="https://openrouter.ai/api/v1",
    )

    model = ChatModelService(settings).build("test/model", temperature=0.6)

    assert model.temperature == 0.6
    assert model.top_p == 0.95
    assert model.extra_body == {"reasoning_effort": "low"}


def test_llm_settings_define_sampling_defaults() -> None:
    settings = LLMSettings(_env_file=None)

    assert settings.temperature == 0.2
    assert settings.query_temperature == 0.3
    assert settings.verdict_temperature == 0.2
    assert settings.top_p == 0.95
    assert settings.extra_body == {"reasoning_effort": "low"}


def test_chat_model_service_reuses_client_per_model_and_temperature() -> None:
    settings = LLMSettings(
        _env_file=None,
        api_key=SecretStr("shared-key"),
        model="test/shared-model",
        base_url="https://example.test/v1",
    )
    service = ChatModelService(settings)

    first = service.build("test/shared-model")
    second = service.build("test/shared-model")
    warmer = service.build("test/shared-model", temperature=0.8)

    assert first is second
    assert warmer is not first
    assert warmer.temperature == 0.8
    assert first.get_client() is second.get_client()


def test_settings_default_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None, llm=LLMSettings(_env_file=None))

    assert settings.llm.base_url == DEFAULT_LLM_BASE_URL


def test_chat_model_service_requires_api_key() -> None:
    settings = LLMSettings(_env_file=None, api_key=None, model="model")

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        ChatModelService(settings)


def test_merge_query_hits_fuses_ranks_and_deduplicates() -> None:
    first = [_hit("a", score=0.9), _hit("b", score=0.8)]
    second = [_hit("b", score=0.7), _hit("c", score=0.6)]

    merged = merge_query_hits([first, second])

    assert [hit.chunk_id for hit in merged] == ["b", "a", "c"]


def test_retrieval_service_retrieves_each_query_and_expands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_query(
        self: RetrievalService,
        query: str,
        **kwargs: object,
    ) -> list[SearchHit]:
        calls.append(query)
        return [_hit(f"hit-{len(calls)}", page=33)]

    monkeypatch.setattr(RetrievalService, "_query", fake_query)
    monkeypatch.setattr(
        "rule_proof.retrieval.service.expand_neighbors",
        lambda db, hits, **kwargs: hits,
    )
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))

    hits = service.retrieve(["query one", "query two"])

    assert calls == ["query one", "query two"]
    assert [hit.chunk_id for hit in hits] == ["hit-1", "hit-2"]


def test_retrieval_service_raises_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(RetrievalService, "_query", lambda self, query, **kwargs: [])
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))

    with pytest.raises(NoRulebookResultsError):
        service.retrieve(["query"])


def test_review_clip_runs_agno_workflow_with_model_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"jpg")
    settings = Settings(
        llm=LLMSettings(
            _env_file=None,
            api_key=SecretStr("key"),
            model="observer/model",
            query_model="query/model",
            verdict_model="verdict/model",
        ),
        video=VideoSettings(_env_file=None),
    )
    calls: list[tuple[str, str]] = []
    agent_inputs: list[object] = []
    dependencies: list[object] = []

    def fake_run(self: object, *, input: object, **kwargs: object) -> SimpleNamespace:
        name = getattr(self, "name", "")
        model = getattr(getattr(self, "model", None), "id", "")
        calls.append((name, model))
        agent_inputs.append(input)
        run_context = kwargs.get("run_context")
        dependencies.append(getattr(run_context, "dependencies", None))
        if name == "clip_observer":
            return SimpleNamespace(
                content=ClipFacts(frames=[FrameObservation(timestamp=0.0, observation="facts")]),
                messages=[],
            )
        if name == "clip_query_planner":
            return SimpleNamespace(content=ClipRuleQueries(queries=["query"]), messages=[])
        if name == "clip_verdict":
            return SimpleNamespace(
                content=ClipVerdict(verdict="Penalty", reason="reason"),
                messages=[],
            )
        raise AssertionError(f"unexpected agent: {name}")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    monkeypatch.setattr(RetrievalService, "retrieve", lambda self, queries: [_hit()])

    verdict = ClipReviewService(settings).review("question", [SelectedFrame(0, 0.0, frame)])

    assert verdict == ClipVerdict(verdict="Penalty", reason="reason")
    assert calls == [
        ("clip_observer", "observer/model"),
        ("clip_query_planner", "query/model"),
        ("clip_verdict", "verdict/model"),
    ]
    assert isinstance(agent_inputs[0], Message)
    assert isinstance(agent_inputs[1], str)
    assert "CLIP FACTS:\n[0.00s] facts" in agent_inputs[1]
    assert "USER QUESTION:\nquestion" in agent_inputs[1]
    assert isinstance(agent_inputs[2], str)
    assert "CLIP FACTS:\n[0.00s] facts" in agent_inputs[2]
    assert "USER QUESTION:\nquestion" in agent_inputs[2]
    assert dependencies == [None, None, None]


def test_review_clip_accepts_missing_frame_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "frame_000001.jpg"
    second = tmp_path / "frame_000002.jpg"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    settings = Settings(
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="observer/model"),
        video=VideoSettings(_env_file=None),
    )
    agent_inputs: list[object] = []

    def fake_run(self: object, *, input: object, **kwargs: object) -> SimpleNamespace:
        name = getattr(self, "name", "")
        agent_inputs.append(input)
        if name == "clip_observer":
            return SimpleNamespace(
                content=ClipFacts(frames=[FrameObservation(timestamp=0.0, observation="facts")]),
                messages=[],
            )
        if name == "clip_query_planner":
            return SimpleNamespace(content=ClipRuleQueries(queries=["query"]), messages=[])
        if name == "clip_verdict":
            return SimpleNamespace(
                content=ClipVerdict(verdict="Penalty", reason="reason"),
                messages=[],
            )
        raise AssertionError(f"unexpected agent: {name}")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)
    monkeypatch.setattr(RetrievalService, "retrieve", lambda self, queries: [_hit()])

    verdict = ClipReviewService(settings).review(
        "question",
        [SelectedFrame(0, 0.0, first), SelectedFrame(1, 0.2, second)],
    )

    assert verdict == ClipVerdict(verdict="Penalty", reason="reason")
    assert isinstance(agent_inputs[1], str)
    assert "CLIP FACTS:\n[0.00s] facts\n\nUSER QUESTION:\nquestion" in agent_inputs[1]


def test_review_clip_rejects_unknown_frame_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = tmp_path / "frame_000001.jpg"
    frame.write_bytes(b"a")
    settings = Settings(
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="observer/model"),
        video=VideoSettings(_env_file=None),
    )

    def fake_run(self: object, *, input: object, **kwargs: object) -> SimpleNamespace:
        name = getattr(self, "name", "")
        if name == "clip_observer":
            return SimpleNamespace(
                content=ClipFacts(frames=[FrameObservation(timestamp=1.0, observation="facts")]),
                messages=[],
            )
        raise AssertionError(f"unexpected agent: {name}")

    monkeypatch.setattr("agno.agent.Agent.run", fake_run)

    with pytest.raises(RuntimeError, match="timestamps not supplied"):
        ClipReviewService(settings).review("question", [SelectedFrame(0, 0.0, frame)])
