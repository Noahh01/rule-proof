from pathlib import Path

import lancedb
import pytest

from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.retrieval.query import (
    SearchHit,
    expand_neighbors,
    rerank_hits,
    search_chunks,
)
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.storage import ChunkRecord, write_chunks
from rule_proof.settings import RetrievalSettings


def _record(
    chunk_id: str,
    text: str,
    vector: list[float],
    *,
    chunk_index: int = 0,
    doc_id: str = "doc",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        source_file="doc.pdf",
        text=text,
        vector=vector,
    )


def test_retrieval_service_reuses_connection(tmp_path: Path) -> None:
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))

    assert service._connection() is service._connection()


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

    hits = search_chunks(lancedb.connect(tmp_path), "hip-drop", vector_a, limit=2)

    assert [hit.chunk_id for hit in hits] == ["a", "b"]
    assert hits[0].source_file == "doc.pdf"
    assert hits[0].page_start == 1
    assert hits[0].relevance_score >= hits[1].relevance_score


def test_search_chunks_requires_ingested_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run ingest"):
        search_chunks(lancedb.connect(tmp_path), "query", [0.0] * VECTOR_DIM, limit=5)


def _hit(
    chunk_id: str,
    score: float,
    *,
    chunk_index: int = 0,
    doc_id: str = "doc",
    is_neighbor: bool = False,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_index=chunk_index,
        page_start=1,
        page_end=1,
        source_file="doc.pdf",
        text=f"text {chunk_id}",
        relevance_score=score,
        is_neighbor=is_neighbor,
    )


def test_rerank_hits_orders_by_score_and_limits() -> None:
    hits = [_hit("a", 0.9), _hit("b", 0.1), _hit("c", 0.5)]

    reranked = rerank_hits(hits, [0.2, 0.9, 0.5], limit=2)

    assert [hit.chunk_id for hit in reranked] == ["b", "c"]
    assert [hit.relevance_score for hit in reranked] == [0.9, 0.5]


def test_rerank_hits_requires_one_score_per_hit() -> None:
    with pytest.raises(ValueError, match="same length"):
        rerank_hits([_hit("a", 0.1)], [0.1, 0.2], limit=1)


def test_expand_neighbors_adds_adjacent_chunks_for_top_hits_only(tmp_path: Path) -> None:
    vector = [0.0] * VECTOR_DIM
    write_chunks(
        tmp_path,
        [
            _record(f"doc-{index:05d}", f"text {index}", vector, chunk_index=index)
            for index in range(4)
        ]
        + [_record("other-00001", "other text", vector, chunk_index=1, doc_id="other")],
    )
    hits = [
        _hit("doc-00002", 0.9, chunk_index=2),
        _hit("doc-00003", 0.4, chunk_index=3),
    ]

    expanded = expand_neighbors(lancedb.connect(tmp_path), hits, limit=1, window=1)

    assert [hit.chunk_id for hit in expanded] == ["doc-00001", "doc-00002", "doc-00003"]
    assert expanded[0].is_neighbor
    assert expanded[1].relevance_score == 0.9
    assert not expanded[1].is_neighbor
    assert expanded[2].relevance_score == 0.4
    assert not expanded[2].is_neighbor


def test_expand_neighbors_disabled_returns_ranked_hits(tmp_path: Path) -> None:
    hits = [_hit("doc-00002", 0.9, chunk_index=2)]

    assert expand_neighbors(lancedb.connect(tmp_path), hits, limit=1, window=0) == hits
