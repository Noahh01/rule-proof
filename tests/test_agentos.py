from pathlib import Path

import pytest
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rule_proof.main import build_agent_os, create_app
from rule_proof.settings import LLMSettings, RetrievalSettings, Settings


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key"), model="test/model"),
        retrieval=RetrievalSettings(_env_file=None, db_path=tmp_path / "lancedb"),
    )


def test_agent_os_registers_clip_review_and_rule_expert(tmp_path: Path) -> None:
    agent_os = build_agent_os(_settings(tmp_path))

    assert agent_os.agents is not None
    assert [agent.id for agent in agent_os.agents] == ["rule-expert"]
    assert agent_os.workflows is not None
    assert [workflow.id for workflow in agent_os.workflows] == ["clip-review"]


def test_agent_os_app_lists_workflow_and_rule_expert_agent(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        workflows = client.get("/workflows")
        detail = client.get("/workflows/clip-review")
        agents = client.get("/agents")
        rule_expert = client.get("/agents/rule-expert")

    assert workflows.status_code == 200
    assert [workflow["id"] for workflow in workflows.json()] == ["clip-review"]
    assert detail.status_code == 200
    schema = detail.json()["input_schema"]
    assert set(schema["properties"]) == {"question", "clip_path", "start_seconds", "end_seconds"}
    assert agents.status_code == 200
    assert [agent["id"] for agent in agents.json()] == ["rule-expert"]
    assert rule_expert.status_code == 200
    assert rule_expert.json()["id"] == "rule-expert"


def test_agent_os_rule_expert_run_returns_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent_os = build_agent_os(_settings(tmp_path))

    async def fake_arun(self: Agent, *args: object, **kwargs: object) -> RunOutput:
        return RunOutput(
            content="A catch requires control [2026 NFL Rulebook p. 31].",
            run_id="run-1",
            session_id="session-1",
            status=RunStatus.completed,
        )

    monkeypatch.setattr(Agent, "arun", fake_arun)
    app = agent_os.get_app()

    with TestClient(app) as client:
        response = client.post(
            "/agents/rule-expert/runs",
            data={
                "message": "What makes a catch complete?",
                "session_id": "session-1",
                "stream": "false",
            },
        )

    assert response.status_code == 200
    assert response.json()["content"] == "A catch requires control [2026 NFL Rulebook p. 31]."


def test_agent_os_workflow_run_rejects_invalid_input(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/workflows/clip-review/runs",
            data={"message": '{"question": "Was it a catch?"}', "stream": "false"},
        )

    assert response.status_code == 400
    assert "clip_path" in response.json()["detail"]
