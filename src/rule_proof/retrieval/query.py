from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import lancedb
from lancedb.rerankers import RRFReranker

from rule_proof.retrieval.embeddings import Embedder
from rule_proof.retrieval.reranker import Reranker
from rule_proof.services.storage import DEFAULT_DB_PATH, TABLE_NAME

DEFAULT_CANDIDATE_LIMIT = 20
DEFAULT_NEIGHBOR_HITS = 2


@lru_cache(maxsize=8)
def _connect_db(db_path: Path) -> lancedb.DBConnection:
    return lancedb.connect(db_path)


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A chunk returned by hybrid search.

    Attributes:
        chunk_id: Unique chunk identifier.
        doc_id: Source document identifier.
        chunk_index: Zero-based position of the chunk within its document.
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        source_file: Original source file name.
        text: Chunk text.
        relevance_score: Final ranking score from hybrid retrieval or reranking.
        is_neighbor: Whether the chunk was added by neighbor expansion.
    """

    chunk_id: str
    doc_id: str
    chunk_index: int
    page_start: int
    page_end: int
    source_file: str
    text: str
    relevance_score: float
    is_neighbor: bool = False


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
    db = _connect_db(db_path)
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
            chunk_index=row["chunk_index"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            source_file=row["source_file"],
            text=row["text"],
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
    db_path: Path,
    hits: list[SearchHit],
    limit: int = DEFAULT_NEIGHBOR_HITS,
    window: int = 1,
) -> list[SearchHit]:
    """Add adjacent chunks around the top-ranked hits from the same document.

    Args:
        db_path: Local LanceDB directory.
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
    db = _connect_db(db_path)
    if TABLE_NAME not in db.list_tables().tables:
        raise ValueError(f"No {TABLE_NAME!r} table in {db_path}; run ingest first.")
    table = db.open_table(TABLE_NAME)
    conditions = []
    for hit in hits[:limit]:
        start = max(0, hit.chunk_index - window)
        end = hit.chunk_index + window
        conditions.append(
            f"(doc_id = {_sql_literal(hit.doc_id)} AND chunk_index BETWEEN {start} AND {end})"
        )
    rows = (
        table.search()
        .where(" OR ".join(conditions))
        .select(
            [
                "chunk_id",
                "doc_id",
                "chunk_index",
                "page_start",
                "page_end",
                "source_file",
                "text",
            ]
        )
        .to_list()
    )
    expanded = {hit.chunk_id: hit for hit in hits}
    for row in rows:
        chunk_id = str(row["chunk_id"])
        if chunk_id in expanded:
            continue
        expanded[chunk_id] = SearchHit(
            chunk_id=chunk_id,
            doc_id=str(row["doc_id"]),
            chunk_index=int(row["chunk_index"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            source_file=str(row["source_file"]),
            text=str(row["text"]),
            relevance_score=0.0,
            is_neighbor=True,
        )
    return sorted(
        expanded.values(),
        key=lambda hit: (hit.source_file, hit.doc_id, hit.chunk_index),
    )


def query_chunks(
    question: str,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 5,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    neighbor_hits: int = DEFAULT_NEIGHBOR_HITS,
) -> list[SearchHit]:
    """Retrieve candidates, rerank them, and expand top hits with neighbors.

    Args:
        question: Natural-language query text.
        db_path: Local LanceDB directory.
        limit: Maximum number of reranked hits to return.
        candidate_limit: Number of hybrid-search candidates to rerank.
        neighbor_hits: Number of top-ranked hits to expand with adjacent chunks.

    Returns:
        Ranked hits plus neighbor chunks in document order.
    """
    embedder = Embedder.load()
    vector = embedder.encode_query(question)
    candidates = search_chunks(
        db_path,
        question,
        vector,
        limit=max(candidate_limit, limit),
    )
    if not candidates:
        return []
    reranker = Reranker.load()
    scores = reranker.score(question, [hit.text for hit in candidates])
    ranked = rerank_hits(candidates, scores, limit)
    return expand_neighbors(db_path, ranked, limit=neighbor_hits)
