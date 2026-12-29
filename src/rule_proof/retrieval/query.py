from dataclasses import dataclass, replace
from functools import lru_cache

import lancedb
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


@lru_cache(maxsize=8)
def _load_documents_table(uri: str) -> dict[str, DocumentRecord]:
    """Load and cache all document metadata rows from a LanceDB store."""
    db = lancedb.connect(uri)
    if DOCUMENTS_TABLE not in db.list_tables().tables:
        raise ValueError(f"No {DOCUMENTS_TABLE!r} table in database; run ingest first.")
    rows = db.open_table(DOCUMENTS_TABLE).to_arrow().to_pylist()
    return {str(row["doc_id"]): DocumentRecord.model_validate(row) for row in rows}


def _load_documents(
    db: lancedb.DBConnection,
    doc_ids: set[str],
) -> dict[str, DocumentRecord]:
    """Load source document metadata for the requested document IDs.

    Args:
        db: Open LanceDB connection.
        doc_ids: Document identifiers to resolve.

    Returns:
        Mapping of document ID to its document record.

    Raises:
        ValueError: If the documents table is missing or a document is not found.
    """
    if not doc_ids:
        return {}
    if DOCUMENTS_TABLE not in db.list_tables().tables:
        raise ValueError(f"No {DOCUMENTS_TABLE!r} table in database; run ingest first.")
    documents = _load_documents_table(str(db.uri))
    missing = doc_ids - documents.keys()
    if missing:
        raise ValueError(f"Missing document metadata for: {', '.join(sorted(missing))}")
    return {doc_id: documents[doc_id] for doc_id in doc_ids}


def search_chunks(
    db: lancedb.DBConnection,
    text: str,
    vector: list[float],
    *,
    limit: int,
) -> list[SearchHit]:
    """Run LanceDB hybrid keyword and vector search over the chunks table.

    Args:
        db: Open LanceDB connection.
        text: Keyword query text for full-text search.
        vector: Query embedding vector for vector search.
        limit: Maximum number of hits to return.

    Returns:
        Fused hits in descending relevance order.

    Raises:
        ValueError: If the chunks table has not been ingested yet.
    """
    table = _table(db)
    rows = (
        table.search(query_type="hybrid")
        .vector(vector)
        .text(text)
        .distance_type("cosine")
        .rerank(RRFReranker())
        .limit(limit)
        .to_list()
    )
    documents = _load_documents(
        db,
        {str(row["doc_id"]) for row in rows},
    )
    return [
        SearchHit(
            chunk_id=int(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            title=documents[str(row["doc_id"])].title,
            source_file=documents[str(row["doc_id"])].source_file,
            source_path=documents[str(row["doc_id"])].source_path,
            text=str(row["text"]),
            relevance_score=float(row["_relevance_score"]),
        )
        for row in rows
    ]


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
    limit: int,
    window: int = 1,
) -> list[SearchHit]:
    """Add adjacent chunks around the top-ranked hits from the same document.

    Args:
        db: Open LanceDB connection.
        hits: Ranked hits to expand.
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
    documents = _load_documents(
        db,
        {str(row["doc_id"]) for row in rows},
    )
    expanded = {(hit.doc_id, hit.chunk_id): hit for hit in hits}
    for row in rows:
        doc_id = str(row["doc_id"])
        chunk_id = int(row["chunk_id"])
        if (doc_id, chunk_id) in expanded:
            continue
        document = documents[doc_id]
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
