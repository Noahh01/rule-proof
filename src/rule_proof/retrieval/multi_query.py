from dataclasses import replace
from pathlib import Path

from rule_proof.retrieval.query import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_NEIGHBOR_HITS,
    SearchHit,
    expand_neighbors,
    query_chunks,
)
from rule_proof.services.storage import DEFAULT_DB_PATH

RRF_K = 60


class NoRulebookResultsError(RuntimeError):
    """Raised when planned rulebook queries return no chunks."""


def merge_query_hits(query_hits: list[list[SearchHit]]) -> list[SearchHit]:
    """Merge ranked hit lists by reciprocal rank fusion and deduplicate chunks.

    Args:
        query_hits: Ranked hit lists, one per retrieval query.

    Returns:
        Deduplicated hits ordered by fused reciprocal-rank score.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, SearchHit] = {}
    for hits in query_hits:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            chunks.setdefault(hit.chunk_id, hit)
    ordered_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [replace(chunks[chunk_id], relevance_score=scores[chunk_id]) for chunk_id in ordered_ids]


def retrieve_rule_chunks(
    queries: list[str],
    *,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 5,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    neighbor_hits: int = DEFAULT_NEIGHBOR_HITS,
) -> list[SearchHit]:
    """Retrieve, merge, and expand rulebook chunks for targeted queries.

    Args:
        queries: Rulebook search queries to run.
        db_path: LanceDB directory.
        limit: Number of merged chunks to keep before expansion.
        candidate_limit: Hybrid-search candidates per query.
        neighbor_hits: Top-ranked hits to expand with adjacent chunks.

    Returns:
        Merged and neighbor-expanded rulebook chunks.

    Raises:
        NoRulebookResultsError: If all queries return no chunks.
    """
    query_hits = [
        query_chunks(
            query,
            db_path=db_path,
            limit=limit,
            candidate_limit=candidate_limit,
            neighbor_hits=0,
        )
        for query in queries
    ]
    merged = merge_query_hits(query_hits)
    if not merged:
        raise NoRulebookResultsError("No rulebook results found")
    top_hits = merged[:limit]
    return expand_neighbors(db_path, top_hits, limit=neighbor_hits)
