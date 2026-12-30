from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from agno.models.message import Message
from pydantic import SecretStr, ValidationError

from rule_proof.agents.clip_observer import (
    CLIP_OBSERVER_INSTRUCTIONS,
    CLIP_OBSERVER_QUESTION,
    build_clip_observer_message,
)
from rule_proof.agents.clip_query_planner import CLIP_QUERY_PLANNER_PROMPT
from rule_proof.agents.clip_verdict import CLIP_VERDICT_PROMPT, build_clip_verdict_prompt
from rule_proof.agents.models import (
    ClipFacts,
    ClipReviewResult,
    ClipRuleQueries,
    ClipVerdict,
)
from rule_proof.retrieval.context import format_context
from rule_proof.retrieval.multi_query import merge_query_hits
from rule_proof.retrieval.query import SearchHit
from rule_proof.retrieval.service import NoRulebookResultsError, RetrievalService
from rule_proof.services.llm import ChatModelService
from rule_proof.services.video_processor import SelectedFrame
from rule_proof.settings import (
    AgentModelSettings,
    LLMSettings,
    RetrievalSettings,
    Settings,
    VideoSettings,
)
from rule_proof.workflows.clip_review import (
    ClipReviewInput,
    ClipReviewService,
)


def _hit(
    chunk_id: int = 1,
    page: int = 33,
    score: float = 0.5,
    *,
    doc_id: str = "doc",
    text: str = "rule text",
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        page_start=page,
        page_end=page,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        text=text,
        relevance_score=score,
    )


def _jpeg(value: int = 0) -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.full((4, 4, 3), value, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def test_build_observer_message_includes_timestamped_frames() -> None:
    message = build_clip_observer_message(
        [SelectedFrame(0, 0.0, _jpeg(1)), SelectedFrame(1, 0.2, _jpeg(2))]
    )

    assert isinstance(message, Message)
    assert message.role == "user"
    content = message.content
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "[0.00s]"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[2] == {"type": "text", "text": "[0.20s]"}
    assert content[-1] == {"type": "text", "text": CLIP_OBSERVER_QUESTION}


def test_build_observer_message_rejects_empty_frames() -> None:
    with pytest.raises(ValueError, match="No frames"):
        build_clip_observer_message([])


def test_agent_prompts_are_nfl_scoped() -> None:
    assert "NFL football play" in CLIP_OBSERVER_INSTRUCTIONS
    assert "NFL rulebook" in CLIP_QUERY_PLANNER_PROMPT
    assert "NFL rules" in CLIP_VERDICT_PROMPT


def test_verdict_prompt_requires_label_and_does_not_infer_exceptions() -> None:
    assert "Begin with the verdict label followed by a colon" in CLIP_VERDICT_PROMPT
    assert "not merely because an exception or permissible act is unproven" in CLIP_VERDICT_PROMPT


def test_clip_review_input_accepts_question_and_clip_path(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"

    review = ClipReviewInput(question="  Was it a catch?  ", clip_path=clip)

    assert review.question == "Was it a catch?"
    assert review.clip_path == clip


def test_clip_review_input_requires_clip_path_and_question(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"

    with pytest.raises(ValidationError):
        ClipReviewInput(question="Was it a catch?")  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="question must not be empty"):
        ClipReviewInput(question="  ", clip_path=clip)


def test_clip_review_input_validates_clip_window(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"

    review = ClipReviewInput(
        question="Was it a catch?",
        clip_path=clip,
        start_seconds=2.0,
        end_seconds=12.0,
    )

    assert review.start_seconds == 2.0
    assert review.end_seconds == 12.0
    with pytest.raises(ValidationError, match="end_seconds must be greater"):
        ClipReviewInput(
            question="Was it a catch?",
            clip_path=clip,
            start_seconds=5.0,
            end_seconds=5.0,
        )


def test_clip_facts_rejects_empty_facts() -> None:
    with pytest.raises(ValidationError, match="must not be empty"):
        ClipFacts(facts="  ")


def test_clip_facts_strips_facts() -> None:
    assert ClipFacts(facts="  line up, then snap  ").facts == "line up, then snap"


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


def test_clip_verdict_accepts_supported_labels() -> None:
    for label in (
        "Penalty",
        "No penalty",
        "Touchdown",
        "No touchdown",
        "Catch",
        "Incomplete pass",
        "Fumble",
        "No fumble",
        "First down",
        "No first down",
        "Insufficient evidence",
    ):
        assert ClipVerdict(verdict=label, reason="reason").verdict == label


def test_clip_verdict_rejects_unknown_label() -> None:
    with pytest.raises(ValidationError):
        ClipVerdict(verdict="Maybe", reason="reason")


def test_format_context_includes_title_and_pages() -> None:
    context = format_context([_hit()])

    assert "[NFL Rulebook p. 33]" in context
    assert "rule text" in context


def test_build_clip_verdict_prompt_uses_context_and_question() -> None:
    prompt = build_clip_verdict_prompt("facts", "question", [_hit()])

    assert "CLIP FACTS:\nfacts" in prompt
    assert "[NFL Rulebook p. 33]" in prompt
    assert "USER QUESTION:\nquestion" in prompt


def test_build_clip_verdict_prompt_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        build_clip_verdict_prompt("facts", "question", [])


def test_chat_model_service_uses_settings_and_sampling() -> None:
    settings = LLMSettings(_env_file=None, api_key=SecretStr("key"))

    model = ChatModelService(settings).build(
        "z-ai/glm-5.3-flash", temperature=0.2, timeout_seconds=60
    )

    assert model.id == "z-ai/glm-5.3-flash"
    assert model.base_url == "https://openrouter.ai/api/v1"
    assert model.temperature == 0.2
    assert model.timeout == 60.0
    assert model.retries == 0
    assert model.max_retries == 0


def test_chat_model_service_applies_temperature_override() -> None:
    settings = LLMSettings(_env_file=None, api_key=SecretStr("key"))

    model = ChatModelService(settings).build("test/model", temperature=0.6, timeout_seconds=60)

    assert model.temperature == 0.6


def test_llm_settings_define_sampling_defaults() -> None:
    settings = LLMSettings(_env_file=None)

    assert settings.clip_observer.temperature == 0.2
    assert settings.clip_query_planner.temperature == 0.3
    assert settings.clip_verdict.temperature == 0.2
    assert settings.clip_verdict.reasoning == "default"
    assert settings.clip_observer.timeout_seconds == 90.0
    assert settings.clip_query_planner.timeout_seconds == 60.0
    assert settings.clip_verdict.timeout_seconds == 60.0
    assert settings.rule_expert.timeout_seconds == 60.0


def test_chat_model_service_configures_verdict_reasoning() -> None:
    settings = LLMSettings(_env_file=None, api_key=SecretStr("key"))
    verdict = settings.clip_verdict

    model = ChatModelService(settings).build(
        verdict.model,
        temperature=verdict.temperature,
        timeout_seconds=verdict.timeout_seconds,
        reasoning=verdict.reasoning,
    )

    assert model.extra_body is None


def test_chat_model_service_reuses_client_per_model_and_temperature() -> None:
    settings = LLMSettings(_env_file=None, api_key=SecretStr("shared-key"))
    service = ChatModelService(settings)

    first = service.build("test/shared-model", temperature=0.2, timeout_seconds=60)
    second = service.build("test/shared-model", temperature=0.2, timeout_seconds=60)
    warmer = service.build("test/shared-model", temperature=0.8, timeout_seconds=60)

    assert first is second
    assert warmer is not first
    assert warmer.temperature == 0.8
    assert first.get_client() is second.get_client()


def test_llm_settings_load_default_models_from_yaml() -> None:
    settings = Settings(_env_file=None, llm=LLMSettings(_env_file=None))

    assert settings.llm.clip_observer.model == "qwen/qwen4-max"
    assert settings.llm.clip_query_planner.model == "qwen/qwen4-35b-a3b"
    assert settings.llm.clip_verdict.model == "qwen/qwen4-35b-a3b"
    assert settings.llm.rule_expert.model == "qwen/qwen4-35b-a3b"


def test_llm_settings_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_CLIP_OBSERVER__MODEL", "env/model")

    assert LLMSettings(_env_file=None).clip_observer.model == "env/model"


def test_chat_model_service_requires_api_key() -> None:
    settings = LLMSettings(_env_file=None, api_key=None)

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        ChatModelService(settings)


def test_agent_model_settings_requires_model() -> None:
    with pytest.raises(ValidationError, match="model must not be empty"):
        AgentModelSettings(model="", temperature=0.2, timeout_seconds=60)


def test_merge_query_hits_fuses_ranks_and_deduplicates() -> None:
    first = [_hit(0, score=0.9), _hit(1, score=0.8)]
    second = [_hit(1, score=0.7), _hit(2, score=0.6)]

    merged = merge_query_hits([first, second])

    assert [hit.chunk_id for hit in merged] == [1, 0, 2]


def test_merge_query_hits_keeps_same_chunk_id_from_different_documents() -> None:
    merged = merge_query_hits([[_hit(0)], [_hit(0, doc_id="other")]])

    assert [(hit.doc_id, hit.chunk_id) for hit in merged] == [("doc", 0), ("other", 0)]


class _FakeEmbedder:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def encode_query(self, text: str) -> list[float]:
        raise AssertionError("retrieve should batch query embeddings")

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[0.0] for _ in texts]


def test_retrieval_service_retrieves_each_query_reranks_once_and_expands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_calls: list[tuple[str, int]] = []
    rerank_calls: list[tuple[list[int], list[str], int]] = []
    expanded_calls: list[list[int]] = []

    def fake_search(
        self: RetrievalService,
        query: str,
        vector: list[float],
        *,
        limit: int,
    ) -> list[SearchHit]:
        search_calls.append((query, limit))
        return [_hit(len(search_calls), page=33)]

    def fake_rerank_for_all_queries(
        self: RetrievalService,
        hits: list[SearchHit],
        queries: list[str],
        *,
        limit: int,
    ) -> list[SearchHit]:
        rerank_calls.append(([hit.chunk_id for hit in hits], list(queries), limit))
        return hits[:limit]

    def fake_expand(
        db: object,
        hits: list[SearchHit],
        **kwargs: object,
    ) -> list[SearchHit]:
        expanded_calls.append([hit.chunk_id for hit in hits])
        return hits

    embedder = _FakeEmbedder()
    monkeypatch.setattr(RetrievalService, "_search_with_vector", fake_search)
    monkeypatch.setattr(RetrievalService, "_documents_map", lambda self: {})
    monkeypatch.setattr(
        RetrievalService,
        "rerank_for_all_queries",
        fake_rerank_for_all_queries,
    )
    monkeypatch.setattr("rule_proof.retrieval.service.expand_neighbors", fake_expand)
    service = RetrievalService(
        RetrievalSettings(_env_file=None, db_path=tmp_path),
        embedder=embedder,  # type: ignore[arg-type]
    )

    hits = service.retrieve(["query one", "query two"])

    assert embedder.batches == [["query one", "query two"]]
    assert search_calls == [("query one", 20), ("query two", 20)]
    assert rerank_calls == [([1, 2], ["query one", "query two"], 5)]
    assert expanded_calls == [[1, 2]]
    assert [hit.chunk_id for hit in hits] == [1, 2]


def test_retrieval_service_reranks_fused_pool_across_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingReranker:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], list[str]]] = []

        def score_queries(
            self,
            queries: list[str],
            texts: list[str],
        ) -> list[list[float]]:
            self.calls.append((list(queries), list(texts)))
            return [
                [9.0 if query == "query two" and text == "target chunk" else 0.5 for text in texts]
                for query in queries
            ]

    q1_hits = [_hit(i, text=f"q1 chunk {i}") for i in range(1, 7)] + [_hit(99, text="target chunk")]
    q2_hits = [
        _hit(200, text="q2 chunk 200"),
        _hit(201, text="q2 chunk 201"),
        _hit(99, text="target chunk"),
    ]
    responses = {"query one": q1_hits, "query two": q2_hits}
    search_calls: list[tuple[str, int]] = []

    def fake_search(
        self: RetrievalService,
        query: str,
        vector: list[float],
        *,
        limit: int,
    ) -> list[SearchHit]:
        search_calls.append((query, limit))
        return responses[query]

    monkeypatch.setattr(RetrievalService, "_search_with_vector", fake_search)
    reranker = RecordingReranker()
    settings = RetrievalSettings(
        _env_file=None,
        db_path=tmp_path,
        neighbor_hits=0,
    )
    service = RetrievalService(
        settings,
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        reranker=reranker,  # type: ignore[arg-type]
    )

    hits = service.retrieve(["query one", "query two"])

    assert search_calls == [("query one", 20), ("query two", 20)]
    assert len(reranker.calls) == 1
    queries, texts = reranker.calls[0]
    assert queries == ["query one", "query two"]
    assert "target chunk" in texts
    assert hits[0].chunk_id == 99
    assert hits[0].relevance_score == 9.0


def test_retrieval_service_raises_when_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RetrievalService,
        "_search_with_vector",
        lambda self, query, vector, *, limit: [],
    )
    service = RetrievalService(
        RetrievalSettings(_env_file=None, db_path=tmp_path),
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
    )

    with pytest.raises(NoRulebookResultsError):
        service.retrieve(["query"])


def test_review_clip_runs_agno_workflow_with_model_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    frame = _jpeg()
    settings = Settings(
        llm=LLMSettings(
            _env_file=None,
            api_key=SecretStr("key"),
            clip_observer=AgentModelSettings(
                model="observer/model", temperature=0.2, timeout_seconds=60
            ),
            clip_query_planner=AgentModelSettings(
                model="query/model", temperature=0.3, timeout_seconds=60
            ),
            clip_verdict=AgentModelSettings(
                model="verdict/model",
                temperature=0.2,
                timeout_seconds=60,
                reasoning="medium",
            ),
        ),
        retrieval=RetrievalSettings(_env_file=None, db_path=tmp_path / "lancedb"),
        video=VideoSettings(_env_file=None),
    )
    calls: list[tuple[str, str]] = []
    agent_inputs: list[object] = []
    dependencies: list[object] = []
    sampled: list[tuple[Path, float, float | None]] = []

    def fake_select(
        source: Path,
        video_settings: VideoSettings,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
    ) -> list[SelectedFrame]:
        assert video_settings == settings.video
        sampled.append((source, start_seconds, end_seconds))
        return [SelectedFrame(0, 0.0, frame)]

    def fake_run(self: object, *, input: object, **kwargs: object) -> SimpleNamespace:
        name = getattr(self, "name", "")
        model = getattr(getattr(self, "model", None), "id", "")
        calls.append((name, model))
        agent_inputs.append(input)
        run_context = kwargs.get("run_context")
        dependencies.append(getattr(run_context, "dependencies", None))
        if name == "clip_observer":
            return SimpleNamespace(
                content=ClipFacts(facts="facts"),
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
    monkeypatch.setattr(
        "rule_proof.workflows.clip_review.select_major_frames",
        fake_select,
    )
    monkeypatch.setattr(RetrievalService, "retrieve", lambda self, queries: [_hit()])

    service = ClipReviewService(
        llm=settings.llm,
        retrieval=settings.retrieval,
        video=settings.video,
    )
    result = service.review("question", clip_path, start_seconds=2.5, end_seconds=12.0)

    assert isinstance(result, ClipReviewResult)
    assert result.verdict == ClipVerdict(verdict="Penalty", reason="reason")
    assert sampled == [(clip_path, 2.5, 12.0)]
    assert len(result.frames) == 1
    assert result.frames[0].timestamp == 0.0
    assert result.frames[0].data_url.startswith("data:image/jpeg;base64,")
    assert calls == [
        ("clip_observer", "observer/model"),
        ("clip_query_planner", "query/model"),
        ("clip_verdict", "verdict/model"),
    ]
    assert isinstance(agent_inputs[0], Message)
    assert isinstance(agent_inputs[1], str)
    assert "CLIP FACTS:\nfacts" in agent_inputs[1]
    assert "USER QUESTION:\nquestion" in agent_inputs[1]
    assert isinstance(agent_inputs[2], str)
    assert "CLIP FACTS:\nfacts" in agent_inputs[2]
    assert "USER QUESTION:\nquestion" in agent_inputs[2]
    assert dependencies == [None, None, None]
