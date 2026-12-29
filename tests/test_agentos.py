from pathlib import Path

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


def test_agent_os_registers_only_clip_review_workflow(tmp_path: Path) -> None:
    agent_os = build_agent_os(_settings(tmp_path))

    assert agent_os.agents is None
    assert agent_os.workflows is not None
    assert [workflow.id for workflow in agent_os.workflows] == ["clip-review"]


def test_agent_os_app_lists_and_describes_clip_review_workflow(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        workflows = client.get("/workflows")
        detail = client.get("/workflows/clip-review")
        agents = client.get("/agents")

    assert workflows.status_code == 200
    assert [workflow["id"] for workflow in workflows.json()] == ["clip-review"]
    assert detail.status_code == 200
    schema = detail.json()["input_schema"]
    assert set(schema["properties"]) == {"question", "clip_path", "start_seconds", "end_seconds"}
    assert agents.status_code == 200
    assert agents.json() == []


def test_agent_os_workflow_run_rejects_invalid_input(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/workflows/clip-review/runs",
            data={"message": '{"question": "Was it a catch?"}', "stream": "false"},
        )

    assert response.status_code == 400
    assert "clip_path" in response.json()["detail"]
