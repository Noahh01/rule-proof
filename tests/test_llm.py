from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rule_proof.llm import (
    LLM,
    VIDEO_TEMPERATURE,
    VIDEO_TOP_P,
    answer_question,
    answer_video_question,
    build_messages,
    build_video_messages,
    format_context,
)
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


class _FakeCompletions:
    def __init__(self, content: str | None) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, object]],
        **kwargs: object,
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _FakeClient:
    def __init__(self, content: str | None) -> None:
        self.completions = _FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


def test_format_context_includes_source_pages_and_chunk_id() -> None:
    context = format_context([_hit()])

    assert "[doc.pdf pp. 4-5 | chunk-1]" in context
    assert "rule text" in context


def test_build_messages_includes_question_and_context() -> None:
    messages = build_messages("What is a facemask foul?", [_hit()])

    assert messages[0]["role"] == "system"
    assert "Cite the source file and page" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert "[doc.pdf pp. 4-5 | chunk-1]" in messages[1]["content"]
    assert "Question: What is a facemask foul?" in messages[1]["content"]


def test_answer_question_calls_llm_with_context() -> None:
    fake_client = _FakeClient("A facemask foul is ... [doc.pdf p. 4]")
    llm = LLM(client=fake_client, model="test/model")  # type: ignore[arg-type]

    answer = answer_question("What is a facemask foul?", [_hit()], llm=llm)

    assert answer == "A facemask foul is ... [doc.pdf p. 4]"
    assert fake_client.completions.calls == [
        {
            "model": "test/model",
            "messages": build_messages("What is a facemask foul?", [_hit()]),
        }
    ]


def test_answer_question_requires_context() -> None:
    with pytest.raises(ValueError, match="No context chunks"):
        answer_question("question", [])


def test_build_video_messages_includes_video_context_and_question() -> None:
    messages = build_video_messages(
        "What happened on this play?",
        "data:video/mp4;base64,YWJj",
        [_hit()],
    )

    assert messages[0]["role"] == "system"
    assert "Cite the source file and page" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    text = content[0]["text"]
    assert "Rulebook context:" in text
    assert "[doc.pdf pp. 4-5 | chunk-1]" in text
    assert "Question: What happened on this play?" in text
    assert content[1] == {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,YWJj"},
    }


def test_answer_video_question_sends_data_url_and_sampling(
    tmp_path: Path,
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    fake_client = _FakeClient("A hold occurred.")
    llm = LLM(client=fake_client, model="test/model")  # type: ignore[arg-type]

    answer = answer_video_question("What happened?", [_hit()], video, llm=llm)

    assert answer == "A hold occurred."
    assert fake_client.completions.calls == [
        {
            "model": "test/model",
            "messages": build_video_messages(
                "What happened?",
                "data:video/mp4;base64,YWJj",
                [_hit()],
            ),
            "temperature": VIDEO_TEMPERATURE,
            "top_p": VIDEO_TOP_P,
        }
    ]


def test_answer_video_question_requires_context(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")

    with pytest.raises(ValueError, match="No context chunks"):
        answer_video_question("What happened?", [], video)


def test_llm_complete_rejects_empty_response() -> None:
    fake_client = _FakeClient(None)
    llm = LLM(client=fake_client, model="test/model")  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="empty response"):
        llm.complete([{"role": "user", "content": "hi"}])


def test_llm_load_requires_api_key() -> None:
    settings = Settings(_env_file=None, llm_api_key=None, llm_model="test/model")

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        LLM.load(settings)


def test_llm_load_requires_model() -> None:
    settings = Settings(
        _env_file=None,
        llm_api_key=SecretStr("key"),
        llm_model=None,
    )

    with pytest.raises(ValueError, match="LLM_MODEL"):
        LLM.load(settings)


def test_settings_defaults_to_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
