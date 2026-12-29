import json
from pathlib import Path

import httpx
import pytest

from rule_proof.agents.models import (
    ClipEvidenceFrame,
    ClipReviewResult,
    ClipVerdict,
)
from rule_proof.settings import AgentOSSettings
from rule_proof.ui import runtime


def test_request_review_posts_clip_path_to_clip_review_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    captured: dict[str, object] = {}
    request = httpx.Request("POST", "http://127.0.0.1:7777/workflows/clip-review/runs")
    response = httpx.Response(
        200,
        request=request,
        json={
            "content": {
                "verdict": {"verdict": "Penalty", "reason": "Rule [rules.pdf p. 12]."},
                "frames": [{"timestamp": 0.4, "data_url": "data:image/jpeg;base64,abc"}],
            }
        },
    )

    def fake_post(url: str, *, data: dict[str, str], timeout: float) -> httpx.Response:
        captured.update({"url": url, "data": data, "timeout": timeout})
        return response

    monkeypatch.setattr(runtime.httpx, "post", fake_post)
    agentos = AgentOSSettings(
        _env_file=None,
        host="localhost",
        port=7777,
        timeout_seconds=30.0,
    )

    result = runtime.request_review("Was there a penalty?", clip_path, agentos)

    assert result == ClipReviewResult(
        verdict=ClipVerdict(verdict="Penalty", reason="Rule [rules.pdf p. 12]."),
        frames=[ClipEvidenceFrame(timestamp=0.4, data_url="data:image/jpeg;base64,abc")],
    )
    assert captured["url"] == "http://localhost:7777/workflows/clip-review/runs"
    assert captured["timeout"] == 30.0
    data = captured["data"]
    assert isinstance(data, dict)
    assert data["stream"] == "false"
    message = json.loads(data["message"])
    assert message == {
        "question": "Was there a penalty?",
        "clip_path": str(clip_path.resolve()),
    }


def test_request_review_sends_selected_clip_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"video")
    captured: dict[str, object] = {}
    request = httpx.Request("POST", "http://127.0.0.1:7777/workflows/clip-review/runs")
    response = httpx.Response(
        200,
        request=request,
        json={
            "content": {
                "verdict": {"verdict": "Penalty", "reason": "Rule [rules.pdf p. 12]."},
                "frames": [],
            }
        },
    )

    def fake_post(url: str, *, data: dict[str, str], timeout: float) -> httpx.Response:
        captured.update({"url": url, "data": data, "timeout": timeout})
        return response

    monkeypatch.setattr(runtime.httpx, "post", fake_post)

    runtime.request_review(
        "Was there a penalty?",
        clip_path,
        AgentOSSettings(_env_file=None),
        start_seconds=2.5,
        end_seconds=9.0,
    )

    data = captured["data"]
    assert isinstance(data, dict)
    message = json.loads(data["message"])
    assert message == {
        "question": "Was there a penalty?",
        "clip_path": str(clip_path.resolve()),
        "start_seconds": 2.5,
        "end_seconds": 9.0,
    }


def test_request_rule_expert_posts_message_and_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    request = httpx.Request("POST", "http://127.0.0.1:7777/agents/rule-expert/runs")
    response = httpx.Response(
        200,
        request=request,
        json={"content": "A catch requires control [2026 NFL Rulebook p. 31]."},
    )

    def fake_post(url: str, *, data: dict[str, str], timeout: float) -> httpx.Response:
        captured.update({"url": url, "data": data, "timeout": timeout})
        return response

    monkeypatch.setattr(runtime.httpx, "post", fake_post)

    answer = runtime.request_rule_expert(
        "What makes a catch complete?",
        "session-123",
        AgentOSSettings(_env_file=None),
    )

    assert answer == "A catch requires control [2026 NFL Rulebook p. 31]."
    assert captured == {
        "url": "http://127.0.0.1:7777/agents/rule-expert/runs",
        "data": {
            "message": "What makes a catch complete?",
            "session_id": "session-123",
            "stream": "false",
        },
        "timeout": 180.0,
    }


def test_request_rule_expert_rejects_missing_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "http://127.0.0.1:7777/agents/rule-expert/runs")
    response = httpx.Response(200, request=request, json={"content": None})
    monkeypatch.setattr(runtime.httpx, "post", lambda *args, **kwargs: response)

    with pytest.raises(runtime.AgentOSError, match="no rule expert answer"):
        runtime.request_rule_expert(
            "What is a catch?",
            "session-123",
            AgentOSSettings(_env_file=None),
        )


def test_agentos_base_url_derives_from_host_and_port() -> None:
    settings = AgentOSSettings(_env_file=None, host="localhost", port=8888)

    assert settings.base_url == "http://localhost:8888"


def test_request_review_reports_agentos_http_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"
    request = httpx.Request("POST", "http://127.0.0.1:7777/workflows/clip-review/runs")
    response = httpx.Response(400, request=request, json={"detail": "bad input"})

    monkeypatch.setattr(runtime.httpx, "post", lambda *args, **kwargs: response)

    with pytest.raises(runtime.AgentOSError, match="400: bad input"):
        runtime.request_review(
            "Was it a catch?",
            clip_path,
            AgentOSSettings(_env_file=None),
        )


def test_request_review_reports_unreachable_agentos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"

    def fail_post(*args: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(runtime.httpx, "post", fail_post)

    with pytest.raises(runtime.AgentOSError, match="Could not reach AgentOS"):
        runtime.request_review(
            "Was it a catch?",
            clip_path,
            AgentOSSettings(_env_file=None),
        )


def test_request_review_rejects_missing_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clip_path = tmp_path / "clip.mp4"
    request = httpx.Request("POST", "http://127.0.0.1:7777/workflows/clip-review/runs")
    response = httpx.Response(200, request=request, json={"status": "ERROR"})

    monkeypatch.setattr(runtime.httpx, "post", lambda *args, **kwargs: response)

    with pytest.raises(runtime.AgentOSError, match="no clip review"):
        runtime.request_review(
            "Was it a catch?",
            clip_path,
            AgentOSSettings(_env_file=None),
        )
