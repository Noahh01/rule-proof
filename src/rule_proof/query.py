from dataclasses import dataclass, replace
from pathlib import Path

import lancedb
from lancedb.rerankers import RRFReranker

from rule_proof.embeddings import Embedder
from rule_proof.reranker import Reranker
from rule_proof.store import DEFAULT_DB_PATH, TABLE_NAME

DEFAULT_CANDIDATE_LIMIT = 20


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
        relevance_score: Final ranking score from hybrid retrieval or reranking.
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


def query_chunks(
    question: str,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 5,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
) -> list[SearchHit]:
    """Retrieve candidates with hybrid search, then rerank with a cross-encoder.

    Args:
        question: Natural-language query text.
        db_path: Local LanceDB directory.
        limit: Maximum number of reranked hits to return.
        candidate_limit: Number of hybrid-search candidates to rerank.

    Returns:
        Top reranked hits in descending relevance order.
    """
    embedder = Embedder.load()
    vector = embedder.encode_query(question)
    del embedder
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
    return rerank_hits(candidates, scores, limit)
