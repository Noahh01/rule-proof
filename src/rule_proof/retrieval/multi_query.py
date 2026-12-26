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
    scores: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], SearchHit] = {}
    for hits in query_hits:
        for rank, hit in enumerate(hits, start=1):
            key = (hit.doc_id, hit.chunk_id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
            chunks.setdefault(key, hit)
    ordered_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [replace(chunks[key], relevance_score=scores[key]) for key in ordered_keys]
