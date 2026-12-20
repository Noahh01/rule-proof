from pathlib import Path

import pytest

from rule_proof.embeddings import VECTOR_DIM
from rule_proof.query import search_chunks
from rule_proof.store import ChunkRecord, write_chunks


def _record(chunk_id: str, text: str, vector: list[float]) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id="doc",
        page_start=1,
        page_end=1,
        source_file="doc.pdf",
        text=text,
        vector=vector,
    )


def test_search_chunks_uses_hybrid_search(tmp_path: Path) -> None:
    vector_a = [1.0] + [0.0] * (VECTOR_DIM - 1)
    vector_b = [0.0, 1.0] + [0.0] * (VECTOR_DIM - 2)
    write_chunks(
        tmp_path,
        [
            _record("a", "hip-drop tackle rule", vector_a),
            _record("b", "field dimensions", vector_b),
        ],
    )

    hits = search_chunks(tmp_path, "hip-drop", vector_a, limit=2)

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert hits[0].source_file == "doc.pdf"
    assert hits[0].page_start == 1
    assert hits[0].relevance_score >= hits[1].relevance_score


def test_search_chunks_requires_ingested_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run ingest"):
        search_chunks(tmp_path, "query", [0.0] * VECTOR_DIM)
