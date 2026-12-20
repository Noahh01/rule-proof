from dataclasses import dataclass
from pathlib import Path

import lancedb
from lancedb.rerankers import RRFReranker

from rule_proof.embeddings import Embedder
from rule_proof.store import DEFAULT_DB_PATH, TABLE_NAME


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk returned by hybrid search.

    Attributes:
        chunk_id: Unique chunk identifier.
        doc_id: Source document identifier.
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        source_file: Original source file name.
        text: Chunk text.
        relevance_score: Fused relevance score from reciprocal rank fusion.
    """

    chunk_id: str
    doc_id: str
    page_start: int
    page_end: int
    source_file: str
    text: str
    relevance_score: float


def search_chunks(
    db_path: Path,
    text: str,
    vector: list[float],
    limit: int = 5,
) -> list[SearchHit]:
    """Run LanceDB hybrid keyword and vector search over the chunks table.

    Args:
        db_path: Local LanceDB directory.
        text: Keyword query text for full-text search.
        vector: Query embedding vector for vector search.
        limit: Maximum number of hits to return.

    Returns:
        Fused hits in descending relevance order.

    Raises:
        ValueError: If the chunks table has not been ingested yet.
    """
    db = lancedb.connect(db_path)
    if TABLE_NAME not in db.list_tables().tables:
        raise ValueError(f"No {TABLE_NAME!r} table in {db_path}; run ingest first.")
    table = db.open_table(TABLE_NAME)
    rows = (
        table.search(query_type="hybrid")
        .vector(vector)
        .text(text)
        .distance_type("cosine")
        .rerank(RRFReranker())
        .limit(limit)
        .to_list()
    )
    return [
        SearchHit(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            source_file=row["source_file"],
            text=row["text"],
            relevance_score=float(row["_relevance_score"]),
        )
        for row in rows
    ]


def query_chunks(
    question: str,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 5,
) -> list[SearchHit]:
    """Embed a query and run hybrid search against the local chunks table.

    Args:
        question: Natural-language query text.
        db_path: Local LanceDB directory.
        limit: Maximum number of hits to return.

    Returns:
        Fused hits in descending relevance order.
    """
    embedder = Embedder.load()
    return search_chunks(db_path, question, embedder.encode_query(question), limit=limit)
