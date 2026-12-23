from dataclasses import replace

from rule_proof.retrieval.query import SearchHit

RRF_K = 60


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
