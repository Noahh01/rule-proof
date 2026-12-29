from pathlib import Path

import lancedb
import pytest
from pydantic import ValidationError

from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.services.storage import (
    DOCUMENTS_TABLE,
    TABLE_NAME,
    ChunkRecord,
    DocumentRecord,
    write_chunks,
    write_documents,
    write_store,
)


def _record(**overrides: object) -> ChunkRecord:
    data: dict[str, object] = {
        "chunk_id": 0,
        "doc_id": "doc",
        "page_start": 1,
        "page_end": 2,
        "text": "hello",
        "vector": [0.0] * VECTOR_DIM,
    }
    data.update(overrides)
    return ChunkRecord(**data)


def _document(**overrides: object) -> DocumentRecord:
    data: dict[str, object] = {
        "doc_id": "doc",
        "title": "doc",
        "source_file": "doc.pdf",
        "source_path": "/tmp/doc.pdf",
        "sha256": "abc",
        "page_count": 1,
        "ingested_at": "2026-01-01T00:00:00+00:00",
    }
    data.update(overrides)
    return DocumentRecord(**data)


def test_write_chunks_creates_minimal_table(tmp_path: Path) -> None:
    write_chunks(tmp_path, [_record()])

    table = lancedb.connect(tmp_path).open_table(TABLE_NAME)
    assert table.schema.names == [
        "chunk_id",
        "doc_id",
        "page_start",
        "page_end",
        "text",
        "vector",
    ]
    assert table.count_rows() == 1


def test_write_documents_creates_metadata_table(tmp_path: Path) -> None:
    write_documents(tmp_path, [_document()])

    table = lancedb.connect(tmp_path).open_table(DOCUMENTS_TABLE)
    assert table.schema.names == [
        "doc_id",
        "title",
        "source_file",
        "source_path",
        "sha256",
        "page_count",
        "ingested_at",
    ]
    assert table.count_rows() == 1


def test_chunk_record_requires_expected_vector_size() -> None:
    with pytest.raises(ValidationError):
        _record(vector=[0.0])


def test_chunk_record_requires_ordered_page_range() -> None:
    with pytest.raises(ValidationError):
        _record(page_start=3, page_end=2)


def test_write_store_drops_partial_tables_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_dump(self: DocumentRecord) -> dict[str, object]:
        raise RuntimeError("boom")

    monkeypatch.setattr(DocumentRecord, "model_dump", fail_dump)

    with pytest.raises(RuntimeError, match="boom"):
        write_store(tmp_path, [_document()], [_record()])

    assert lancedb.connect(tmp_path).list_tables().tables == []
