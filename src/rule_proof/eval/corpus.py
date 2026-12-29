from pathlib import Path

import lancedb

from rule_proof.services.storage import DOCUMENTS_TABLE, TABLE_NAME


def valid_pages_from_store(db_path: Path) -> set[int]:
    """Return one-based corpus pages from the ingested LanceDB store.

    Args:
        db_path: Local LanceDB directory.

    Returns:
        Page numbers covered by the ingested document metadata or chunks.

    Raises:
        ValueError: If no ingested rulebook pages are found.
    """
    db = lancedb.connect(db_path)
    tables = set(db.list_tables().tables)
    pages: set[int] = set()
    if DOCUMENTS_TABLE in tables:
        rows = db.open_table(DOCUMENTS_TABLE).to_arrow().select(["page_count"]).to_pylist()
        for row in rows:
            page_count = int(row["page_count"])
            if page_count > 0:
                pages.update(range(1, page_count + 1))
    if TABLE_NAME in tables:
        arrow = db.open_table(TABLE_NAME).to_arrow().select(["page_start", "page_end"])
        starts = arrow["page_start"].to_pylist()
        ends = arrow["page_end"].to_pylist()
        for start, end in zip(starts, ends, strict=True):
            if start >= 1 and end >= start:
                pages.update(range(int(start), int(end) + 1))
    if not pages:
        raise ValueError(f"No ingested rulebook pages found in {db_path}; run ingestion first.")
    return pages
