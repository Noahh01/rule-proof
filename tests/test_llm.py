from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from rule_proof.llm import (
    CLIP_REVIEW_EXTRA_BODY,
    CLIP_REVIEW_SYSTEM_PROMPT,
    CLIP_REVIEW_TEMPERATURE,
    CLIP_REVIEW_TOP_P,
    CLIP_VERDICT_RESPONSE_FORMAT,
    LLM,
    ClipVerdict,
    answer_question,
    answer_video_question,
    build_clip_messages,
    build_messages,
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


def test_build_clip_messages_includes_frames_context_and_question(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    second = tmp_path / "frame_000002.jpg"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    messages = build_clip_messages(
        "What happened on this play?",
        [_hit()],
        [first, second],
        fps=5,
    )

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == CLIP_REVIEW_SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "[0.0s]"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,YQ=="},
    }
    assert content[2] == {"type": "text", "text": "[0.2s]"}
    assert content[3] == {
        "type": "image_url",
        "image_url": {"url": "data:image/jpeg;base64,Yg=="},
    }
    assert content[4]["type"] == "text"
    text = content[4]["text"]
    assert "Rulebook context:" in text
    assert "[doc.pdf pp. 4-5 | chunk-1]" in text
    assert "Question: What happened on this play?" in text


def test_answer_video_question_sends_frames_and_sampling(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    second = tmp_path / "frame_000002.jpg"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    fake_client = _FakeClient(
        '{"clip_facts":"No contact visible with the ball.","finding":"No penalty",'
        '"reason":"No foul visible [doc.pdf p. 4]."}'
    )
    llm = LLM(client=fake_client, model="test/model")  # type: ignore[arg-type]

    answer = answer_video_question(
        "What happened?",
        [_hit()],
        [first, second],
        fps=5,
        llm=llm,
    )

    assert answer == ClipVerdict(
        clip_facts="No contact visible with the ball.",
        finding="No penalty",
        reason="No foul visible [doc.pdf p. 4].",
    )
    assert fake_client.completions.calls == [
        {
            "model": "test/model",
            "messages": build_clip_messages(
                "What happened?",
                [_hit()],
                [first, second],
                fps=5,
            ),
            "temperature": CLIP_REVIEW_TEMPERATURE,
            "top_p": CLIP_REVIEW_TOP_P,
            "extra_body": CLIP_REVIEW_EXTRA_BODY,
            "response_format": CLIP_VERDICT_RESPONSE_FORMAT,
        }
    ]


def test_answer_video_question_uses_glm_sampling_options(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    first.write_bytes(b"a")
    fake_client = _FakeClient('{"clip_facts":"facts","finding":"No penalty","reason":"reason"}')
    llm = LLM(client=fake_client, model="z-ai/glm-5.3-flash")  # type: ignore[arg-type]

    answer_video_question("What happened?", [_hit()], [first], fps=5, llm=llm)

    call = fake_client.completions.calls[0]
    assert call["temperature"] == 1.0
    assert call["top_p"] == 0.95
    assert "extra_body" not in call


def test_answer_video_question_rejects_invalid_verdict(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    first.write_bytes(b"a")
    fake_client = _FakeClient('{"clip_facts":"unclear","finding":"Maybe","reason":"unclear"}')
    llm = LLM(client=fake_client, model="test/model")  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="invalid clip verdict"):
        answer_video_question("What happened?", [_hit()], [first], fps=5, llm=llm)


def test_answer_video_question_requires_context_and_frames(tmp_path: Path) -> None:
    first = tmp_path / "frame_000001.jpg"
    first.write_bytes(b"a")

    with pytest.raises(ValueError, match="No context chunks"):
        answer_video_question("What happened?", [], [first], fps=5)
    with pytest.raises(ValueError, match="No frames"):
        answer_video_question("What happened?", [_hit()], [], fps=5)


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
