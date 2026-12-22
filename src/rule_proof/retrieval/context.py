from rule_proof.retrieval.query import SearchHit


def _page_range(hit: SearchHit) -> str:
    """Format a hit's page span for citations.

    Args:
        hit: Search hit with page metadata.

    Returns:
        Page label such as ``p. 4`` or ``pp. 4-5``.
    """
    if hit.page_start == hit.page_end:
        return f"p. {hit.page_start}"
    return f"pp. {hit.page_start}-{hit.page_end}"


def format_context(hits: list[SearchHit]) -> str:
    """Format retrieved chunks into labeled rulebook context.

    Args:
        hits: Retrieved context chunks.

    Returns:
        Context chunks separated by blank lines with source and page labels.
    """
    return "\n\n".join(
        f"[{hit.source_file} {_page_range(hit)} | {hit.chunk_id}]\n{hit.text}" for hit in hits
    )
