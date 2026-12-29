from pathlib import Path

import lancedb
import pytest
from pydantic import SecretStr

from rule_proof import main
from rule_proof.ingest import pipeline
from rule_proof.services.storage import (
    DOCUMENTS_TABLE,
    TABLE_NAME,
    chunks_schema,
    documents_schema,
)
from rule_proof.settings import (
    AgentOSSettings,
    IngestSettings,
    LLMSettings,
    RetrievalSettings,
    Settings,
)


def _settings(
    tmp_path: Path,
    *,
    pdf_path: Path | None = None,
    port: int = 7777,
) -> Settings:
    return Settings(
        _env_file=None,
        llm=LLMSettings(_env_file=None, api_key=SecretStr("key")),
        retrieval=RetrievalSettings(_env_file=None, db_path=tmp_path / "lancedb"),
        ingest=IngestSettings(
            _env_file=None,
            pdf_path=pdf_path or tmp_path / "rulebook.pdf",
            title="2026 NFL Rulebook",
        ),
        agentos=AgentOSSettings(_env_file=None, port=port),
    )


def test_ensure_rulebook_ingested_skips_existing_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "lancedb"
    db = lancedb.connect(db_path)
    db.create_table(TABLE_NAME, data=[{"x": 1}])
    db.create_table(DOCUMENTS_TABLE, data=[{"x": 1}])

    def fail_ingest(*args: object, **kwargs: object) -> int:
        raise AssertionError("ingest should not run")

    monkeypatch.setattr(pipeline, "ingest_pdf", fail_ingest)
    settings = _settings(tmp_path)

    assert pipeline.ensure_rulebook_ingested(settings.retrieval, settings.ingest) == 0


def test_ensure_rulebook_ingested_ingests_empty_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "lancedb"
    db = lancedb.connect(db_path)
    db.create_table(TABLE_NAME, schema=chunks_schema())
    db.create_table(DOCUMENTS_TABLE, schema=documents_schema())
    pdf_path = tmp_path / "rulebook.pdf"
    pdf_path.write_bytes(b"%PDF")
    settings = _settings(tmp_path, pdf_path=pdf_path)
    monkeypatch.setattr(pipeline, "ingest_pdf", lambda *args, **kwargs: 5)

    assert pipeline.ensure_rulebook_ingested(settings.retrieval, settings.ingest) == 5


def test_ensure_rulebook_ingested_ingests_missing_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "rulebook.pdf"
    pdf_path.write_bytes(b"%PDF")
    settings = _settings(tmp_path, pdf_path=pdf_path)
    captured: dict[str, object] = {}

    def fake_ingest(
        path: Path,
        retrieval: RetrievalSettings,
        ingest: IngestSettings,
        *,
        title: str | None = None,
    ) -> int:
        captured.update({"path": path, "retrieval": retrieval, "ingest": ingest, "title": title})
        return 12

    monkeypatch.setattr(pipeline, "ingest_pdf", fake_ingest)

    assert pipeline.ensure_rulebook_ingested(settings.retrieval, settings.ingest) == 12
    assert captured == {
        "path": pdf_path,
        "retrieval": settings.retrieval,
        "ingest": settings.ingest,
        "title": "2026 NFL Rulebook",
    }


def test_ensure_rulebook_ingested_requires_missing_pdf(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    with pytest.raises(FileNotFoundError, match="Rulebook PDF not found"):
        pipeline.ensure_rulebook_ingested(settings.retrieval, settings.ingest)


def test_main_ingests_before_serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path, port=8000)
    calls: list[str] = []
    served: dict[str, object] = {}

    def fake_ensure(retrieval: RetrievalSettings, ingest: IngestSettings) -> int:
        calls.append("ingest")
        assert retrieval is settings.retrieval
        assert ingest is settings.ingest
        return 0

    built: dict[str, object] = {}

    def fake_build_rule_agent(config: Settings, retrieval: object) -> object:
        assert config is settings
        built["rule_retrieval"] = retrieval
        return "rule-agent"

    def fake_create_app(
        config: Settings,
        *,
        clip_service: object = None,
        rule_agent: object = None,
    ) -> object:
        assert config is settings
        assert clip_service is not None
        assert clip_service.warmed is True
        assert rule_agent == "rule-agent"
        return "app"

    class FakeClipReviewService:
        def __init__(
            self,
            *,
            llm: object,
            retrieval: object,
            video: object,
            retrieval_service: object = None,
        ) -> None:
            assert llm is settings.llm
            assert retrieval is settings.retrieval
            assert video is settings.video
            assert retrieval_service is not None
            built["clip_retrieval"] = retrieval_service
            self.warmed = False

        def warm(self) -> None:
            calls.append("warm-clip")
            self.warmed = True

        @property
        def workflow(self) -> object:
            return "workflow"

    def fake_run(app: object, *, port: int) -> None:
        calls.append("serve")
        served.update({"app": app, "port": port})

    class FakeUI:
        def __init__(self) -> None:
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    ui = FakeUI()

    def fake_popen(command: list[str]) -> FakeUI:
        calls.append("ui")
        assert command == [
            main.sys.executable,
            "-m",
            "streamlit",
            "run",
            str(main.UI_APP_PATH),
        ]
        return ui

    monkeypatch.setattr(main, "Settings", lambda: settings)
    monkeypatch.setattr(main, "ensure_rulebook_ingested", fake_ensure)
    monkeypatch.setattr(main, "ClipReviewService", FakeClipReviewService)
    monkeypatch.setattr(main, "_build_rule_agent", fake_build_rule_agent)
    monkeypatch.setattr(main, "create_app", fake_create_app)
    monkeypatch.setattr(main.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(main.uvicorn, "run", fake_run)

    main.main()

    assert calls == ["ingest", "warm-clip", "ui", "serve"]
    assert built["clip_retrieval"] is built["rule_retrieval"]
    assert served == {"app": "app", "port": 8000}
    assert ui.terminated is True
