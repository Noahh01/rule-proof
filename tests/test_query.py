from pathlib import Path

import lancedb
import pyarrow as pa
import pytest

from rule_proof.retrieval.embeddings import VECTOR_DIM
from rule_proof.retrieval.query import (
    SearchHit,
    expand_neighbors,
    load_documents,
    rerank_hits,
    search_chunks,
    search_chunks_multi,
)
from rule_proof.retrieval.service import RetrievalService
from rule_proof.services.storage import (
    ChunkRecord,
    DocumentRecord,
    write_chunks,
    write_documents,
)
from rule_proof.settings import RetrievalSettings


def _document(
    doc_id: str = "doc",
    *,
    source_file: str = "doc.pdf",
    source_path: str = "/tmp/doc.pdf",
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        title="doc",
        source_file=source_file,
        source_path=source_path,
        sha256="abc",
        page_count=1,
        ingested_at="2026-01-01T00:00:00+00:00",
    )


def _record(
    chunk_id: int,
    text: str,
    vector: list[float],
    *,
    doc_id: str = "doc",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        page_start=1,
        page_end=1,
        text=text,
        vector=vector,
    )


def test_retrieval_service_reuses_connection(tmp_path: Path) -> None:
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))

    assert service._connection() is service._connection()


def test_retrieval_service_warm_preloads_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))
    calls: list[str] = []
    monkeypatch.setattr(service, "_get_embedder", lambda: calls.append("embedder"))
    monkeypatch.setattr(service, "_get_reranker", lambda: calls.append("reranker"))
    monkeypatch.setattr(service, "_connection", lambda: calls.append("connection"))

    service.warm()

    assert calls == ["embedder", "reranker", "connection"]


def test_search_chunks_uses_hybrid_search(tmp_path: Path) -> None:
    vector_a = [1.0] + [0.0] * (VECTOR_DIM - 1)
    vector_b = [0.0, 1.0] + [0.0] * (VECTOR_DIM - 2)
    write_documents(tmp_path, [_document()])
    write_chunks(
        tmp_path,
        [
            _record(0, "hip-drop tackle rule", vector_a),
            _record(1, "field dimensions", vector_b),
        ],
    )

    db = lancedb.connect(tmp_path)
    hits = search_chunks(
        db,
        "hip-drop",
        vector_a,
        documents=load_documents(db),
        limit=2,
    )

    assert [hit.chunk_id for hit in hits] == [0, 1]
    assert hits[0].source_file == "doc.pdf"
    assert hits[0].source_path == "/tmp/doc.pdf"
    assert hits[0].page_start == 1
    assert hits[0].relevance_score >= hits[1].relevance_score


def _candidate_table(rows: list[tuple[int, str, int]]) -> pa.Table:
    return pa.table(
        {
            "chunk_id": [row[0] for row in rows],
            "doc_id": [row[1] for row in rows],
            "page_start": [1] * len(rows),
            "page_end": [1] * len(rows),
            "text": [f"text {row[0]}" for row in rows],
            "vector": [[0.0]] * len(rows),
            "_rowid": [row[2] for row in rows],
            "_relevance_score": [0.0] * len(rows),
        }
    )


def test_search_chunks_multi_fuses_ranks_and_deduplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = [0.0] * VECTOR_DIM
    write_documents(tmp_path, [_document()])
    write_chunks(
        tmp_path,
        [_record(index, f"text {index}", vector) for index in range(3)],
    )
    tables = {
        "query one": _candidate_table([(0, "doc", 10), (1, "doc", 11), (2, "doc", 12)]),
        "query two": _candidate_table([(2, "doc", 12), (0, "doc", 10), (1, "doc", 11)]),
    }
    monkeypatch.setattr(
        "rule_proof.retrieval.query._hybrid_table",
        lambda table, text, vector, *, limit: tables[text],
    )
    db = lancedb.connect(tmp_path)

    hits = search_chunks_multi(
        db,
        ["query one", "query two"],
        [vector, vector],
        documents=load_documents(db),
        limit=3,
    )

    assert [hit.chunk_id for hit in hits] == [0, 2, 1]
    assert hits[0].relevance_score > hits[1].relevance_score > hits[2].relevance_score


def test_search_chunks_multi_keeps_same_chunk_id_from_different_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = [0.0] * VECTOR_DIM
    write_documents(tmp_path, [_document(), _document("other", source_file="other.pdf")])
    write_chunks(
        tmp_path,
        [
            _record(0, "doc text", vector),
            _record(0, "other text", vector, doc_id="other"),
        ],
    )
    tables = [
        _candidate_table([(0, "doc", 1)]),
        _candidate_table([(0, "other", 2)]),
    ]
    monkeypatch.setattr(
        "rule_proof.retrieval.query._hybrid_table",
        lambda table, text, vector, *, limit: tables.pop(0),
    )
    db = lancedb.connect(tmp_path)

    hits = search_chunks_multi(
        db,
        ["query one", "query two"],
        [vector, vector],
        documents=load_documents(db),
        limit=2,
    )

    assert {(hit.doc_id, hit.chunk_id) for hit in hits} == {("doc", 0), ("other", 0)}
    assert len(hits) == 2


def test_retrieval_service_loads_documents_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_documents(tmp_path, [_document()])
    calls: list[object] = []
    original = load_documents

    def counting_load(db: lancedb.DBConnection) -> dict[str, DocumentRecord]:
        calls.append(db)
        return original(db)

    monkeypatch.setattr("rule_proof.retrieval.service.load_documents", counting_load)
    service = RetrievalService(RetrievalSettings(_env_file=None, db_path=tmp_path))

    assert service._documents_map() is service._documents_map()
    assert len(calls) == 1


def test_search_chunks_requires_ingested_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run ingest"):
        search_chunks(
            lancedb.connect(tmp_path),
            "query",
            [0.0] * VECTOR_DIM,
            documents={},
            limit=5,
        )


def test_search_chunks_requires_document_metadata(tmp_path: Path) -> None:
    vector = [0.0] * VECTOR_DIM
    write_chunks(tmp_path, [_record(0, "rule text", vector)])

    with pytest.raises(ValueError, match="Missing document metadata"):
        search_chunks(
            lancedb.connect(tmp_path),
            "rule",
            vector,
            documents={},
            limit=5,
        )


def test_load_documents_requires_documents_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="documents"):
        load_documents(lancedb.connect(tmp_path))


def _hit(
    chunk_id: int,
    score: float,
    *,
    doc_id: str = "doc",
    is_neighbor: bool = False,
) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        doc_id=doc_id,
        page_start=1,
        page_end=1,
        title="NFL Rulebook",
        source_file="doc.pdf",
        source_path="/tmp/doc.pdf",
        text=f"text {chunk_id}",
        relevance_score=score,
        is_neighbor=is_neighbor,
    )


def test_rerank_hits_orders_by_score_and_limits() -> None:
    hits = [_hit(0, 0.9), _hit(1, 0.1), _hit(2, 0.5)]

    reranked = rerank_hits(hits, [0.2, 0.9, 0.5], limit=2)

    assert [hit.chunk_id for hit in reranked] == [1, 2]
    assert [hit.relevance_score for hit in reranked] == [0.9, 0.5]


def test_rerank_hits_requires_one_score_per_hit() -> None:
    with pytest.raises(ValueError, match="same length"):
        rerank_hits([_hit(0, 0.1)], [0.1, 0.2], limit=1)


def test_expand_neighbors_adds_adjacent_chunks_for_top_hits_only(tmp_path: Path) -> None:
    vector = [0.0] * VECTOR_DIM
    write_documents(tmp_path, [_document(), _document("other", source_file="other.pdf")])
    write_chunks(
        tmp_path,
        [_record(index, f"text {index}", vector) for index in range(4)]
        + [_record(1, "other text", vector, doc_id="other")],
    )
    hits = [
        _hit(2, 0.9),
        _hit(3, 0.4),
    ]

    db = lancedb.connect(tmp_path)
    expanded = expand_neighbors(
        db,
        hits,
        documents=load_documents(db),
        limit=1,
        window=1,
    )

    assert [hit.chunk_id for hit in expanded] == [1, 2, 3]
    assert expanded[0].is_neighbor
    assert expanded[1].relevance_score == 0.9
    assert not expanded[1].is_neighbor
    assert expanded[2].relevance_score == 0.4
    assert not expanded[2].is_neighbor


def test_expand_neighbors_disabled_returns_ranked_hits(tmp_path: Path) -> None:
    hits = [_hit(2, 0.9)]

    assert (
        expand_neighbors(
            lancedb.connect(tmp_path),
            hits,
            documents={},
            limit=1,
            window=0,
        )
        == hits
    )
