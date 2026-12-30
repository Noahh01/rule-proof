from collections.abc import Mapping
from dataclasses import dataclass, replace

import lancedb
import pyarrow as pa
from lancedb.rerankers import RRFReranker
from lancedb.table import Table

from rule_proof.services.storage import DOCUMENTS_TABLE, TABLE_NAME, DocumentRecord


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk returned by hybrid search.

    Attributes:
        chunk_id: Unique chunk identifier within its document.
        doc_id: Identifier of the source document.
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        title: Human-readable document title.
        source_file: Original source file name.
        source_path: Resolved path to the source file.
        text: Chunk text.
        relevance_score: Final ranking score from hybrid retrieval or reranking.
        is_neighbor: Whether the chunk was added by neighbor expansion.
    """

    chunk_id: int
    doc_id: str
    page_start: int
    page_end: int
    title: str
    source_file: str
    source_path: str
    text: str
    relevance_score: float
    is_neighbor: bool = False


def _table(db: lancedb.DBConnection) -> Table:
    """Open the chunks table or raise if ingest has not run."""
    if TABLE_NAME not in db.list_tables().tables:
        raise ValueError(f"No {TABLE_NAME!r} table in database; run ingest first.")
    return db.open_table(TABLE_NAME)


def load_documents(db: lancedb.DBConnection) -> dict[str, DocumentRecord]:
    """Load all source document metadata from the documents table.

    Args:
        db: Open LanceDB connection.

    Returns:
        Mapping of document ID to its document record.

    Raises:
        ValueError: If the documents table is missing.
    """
    if DOCUMENTS_TABLE not in db.list_tables().tables:
        raise ValueError(f"No {DOCUMENTS_TABLE!r} table in database; run ingest first.")
    rows = db.open_table(DOCUMENTS_TABLE).to_arrow().to_pylist()
    return {str(row["doc_id"]): DocumentRecord.model_validate(row) for row in rows}


def _document(documents: dict[str, DocumentRecord], doc_id: str) -> DocumentRecord:
    """Return one document's metadata or raise if it is missing."""
    document = documents.get(doc_id)
    if document is None:
        raise ValueError(f"Missing document metadata for: {doc_id}")
    return document


def _hybrid_table(
    table: Table,
    text: str,
    vector: list[float],
    *,
    limit: int,
) -> pa.Table:
    """Return hybrid-search candidates with row ids and hit columns."""
    return (
        table.search(query_type="hybrid")
        .vector(vector)
        .text(text)
        .distance_type("cosine")
        .rerank(RRFReranker())
        .with_row_id(True)
        .limit(limit)
        .to_arrow()
    )


def _hit_from_row(
    row: Mapping[str, object],
    documents: dict[str, DocumentRecord],
) -> SearchHit:
    """Convert a search result row to a hit with document metadata."""
    doc_id = str(row["doc_id"])
    document = _document(documents, doc_id)
    return SearchHit(
        chunk_id=int(row["chunk_id"]),
        doc_id=doc_id,
        page_start=int(row["page_start"]),
        page_end=int(row["page_end"]),
        title=document.title,
        source_file=document.source_file,
        source_path=document.source_path,
        text=str(row["text"]),
        relevance_score=float(row["_relevance_score"]),
    )


def search_chunks(
    db: lancedb.DBConnection,
    text: str,
    vector: list[float],
    *,
    documents: dict[str, DocumentRecord],
    limit: int,
) -> list[SearchHit]:
    """Run LanceDB hybrid keyword and vector search over the chunks table.

    Args:
        db: Open LanceDB connection.
        text: Keyword query text for full-text search.
        vector: Query embedding vector for vector search.
        documents: Source document metadata by document ID.
        limit: Maximum number of hits to return.

    Returns:
        Fused hits in descending relevance order.

    Raises:
        ValueError: If the chunks table has not been ingested yet or metadata is missing.
    """
    rows = _hybrid_table(_table(db), text, vector, limit=limit).to_pylist()
    return [_hit_from_row(row, documents) for row in rows]


def search_chunks_multi(
    db: lancedb.DBConnection,
    queries: list[str],
    vectors: list[list[float]],
    *,
    documents: dict[str, DocumentRecord],
    limit: int,
) -> list[SearchHit]:
    """Run hybrid search for several queries and fuse the results with RRF.

    Args:
        db: Open LanceDB connection.
        queries: Query texts for full-text search.
        vectors: Query embedding vectors aligned with queries.
        documents: Source document metadata by document ID.
        limit: Maximum number of fused hits to return.

    Returns:
        Deduplicated hits in fused reciprocal-rank order.

    Raises:
        ValueError: If the chunks table has not been ingested yet or metadata is missing.
    """
    table = _table(db)
    tables = [
        _hybrid_table(table, query, vector, limit=limit).drop(["vector", "_relevance_score"])
        for query, vector in zip(queries, vectors, strict=True)
    ]
    tables = [result for result in tables if result.num_rows]
    if not tables:
        return []
    rows = RRFReranker().rerank_multivector(tables, deduplicate=True).to_pylist()[:limit]
    return [_hit_from_row(row, documents) for row in rows]


def rerank_hits(
    hits: list[SearchHit],
    scores: list[float],
    limit: int,
) -> list[SearchHit]:
    """Order hits by reranker score and keep the best ones.

    Args:
        hits: Candidate hits to rerank.
        scores: One relevance score per hit.
        limit: Maximum number of hits to return.

    Returns:
        Top hits in descending score order with updated relevance scores.

    Raises:
        ValueError: If scores and hits have different lengths.
    """
    if len(hits) != len(scores):
        raise ValueError("scores must have the same length as hits")
    ranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    return [replace(hit, relevance_score=score) for hit, score in ranked[:limit]]


def _sql_literal(value: str) -> str:
    """Escape a string for literal use in a LanceDB SQL filter.

    Args:
        value: Raw string value.

    Returns:
        Single-quoted SQL literal.
    """
    return "'" + value.replace("'", "''") + "'"


def expand_neighbors(
    db: lancedb.DBConnection,
    hits: list[SearchHit],
    *,
    documents: dict[str, DocumentRecord],
    limit: int,
    window: int = 1,
) -> list[SearchHit]:
    """Add adjacent chunks around the top-ranked hits from the same document.

    Args:
        db: Open LanceDB connection.
        hits: Ranked hits to expand.
        documents: Source document metadata by document ID.
        limit: Number of top-ranked hits to expand.
        window: Number of chunks before and after each expanded hit.

    Returns:
        Deduplicated chunks in document order: all ranked hits plus neighbors
        of the first ``limit`` hits.

    Raises:
        ValueError: If the chunks table has not been ingested yet or window is negative.
    """
    if not hits:
        return []
    if window < 0:
        raise ValueError("window must be non-negative")
    if limit <= 0 or window == 0:
        return hits
    table = _table(db)
    conditions = []
    for hit in hits[:limit]:
        start = max(0, hit.chunk_id - window)
        end = hit.chunk_id + window
        conditions.append(
            f"(doc_id = {_sql_literal(hit.doc_id)} AND chunk_id BETWEEN {start} AND {end})"
        )
    rows = (
        table.search()
        .where(" OR ".join(conditions))
        .select(
            [
                "chunk_id",
                "doc_id",
                "page_start",
                "page_end",
                "text",
            ]
        )
        .to_list()
    )
    expanded = {(hit.doc_id, hit.chunk_id): hit for hit in hits}
    for row in rows:
        doc_id = str(row["doc_id"])
        chunk_id = int(row["chunk_id"])
        if (doc_id, chunk_id) in expanded:
            continue
        document = _document(documents, doc_id)
        expanded[(doc_id, chunk_id)] = SearchHit(
            chunk_id=chunk_id,
            doc_id=doc_id,
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            title=document.title,
            source_file=document.source_file,
            source_path=document.source_path,
            text=str(row["text"]),
            relevance_score=0.0,
            is_neighbor=True,
        )
    return sorted(
        expanded.values(),
        key=lambda hit: (hit.source_file, hit.doc_id, hit.chunk_id),
    )
