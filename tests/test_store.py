from pathlib import Path

import lancedb
import pytest
from pydantic import ValidationError

from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.services.storage import TABLE_NAME, ChunkRecord, write_chunks


def _record(**overrides: object) -> ChunkRecord:
    data: dict[str, object] = {
        "chunk_id": "doc-00000",
        "doc_id": "doc",
        "chunk_index": 0,
        "page_start": 1,
        "page_end": 2,
        "source_file": "doc.pdf",
        "text": "hello",
        "vector": [0.0] * VECTOR_DIM,
    }
    data.update(overrides)
    return ChunkRecord(**data)


def test_write_chunks_creates_minimal_table(tmp_path: Path) -> None:
    write_chunks(tmp_path, [_record()])

    table = lancedb.connect(tmp_path).open_table(TABLE_NAME)
    assert table.schema.names == [
        "chunk_id",
        "doc_id",
        "chunk_index",
        "page_start",
        "page_end",
        "source_file",
        "text",
        "vector",
    ]
    assert table.count_rows() == 1


def test_chunk_record_requires_expected_vector_size() -> None:
    with pytest.raises(ValidationError):
        _record(vector=[0.0])


def test_chunk_record_requires_ordered_page_range() -> None:
    with pytest.raises(ValidationError):
        _record(page_start=3, page_end=2)
