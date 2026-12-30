import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import lancedb

from rule_proof.ingest.chunking import build_chunker, chunk_pages
from rule_proof.ingest.pdf import extract_pages, filter_rule_pages
from rule_proof.retrieval.embeddings import Embedder
from rule_proof.services.storage import (
    DOCUMENTS_TABLE,
    TABLE_NAME,
    ChunkRecord,
    DocumentRecord,
    write_store,
)
from rule_proof.settings import IngestSettings, RetrievalSettings


def _default_title(pdf_path: Path) -> str:
    """Build a readable fallback title from the PDF filename stem."""
    return re.sub(r"[-_\s]+", " ", pdf_path.stem).strip()


def ingest_pdf(
    pdf_path: Path,
    retrieval: RetrievalSettings,
    ingest: IngestSettings,
    *,
    title: str | None = None,
) -> int:
    """Ingest a PDF into the local LanceDB document and chunk tables and return the chunk count.

    Args:
        pdf_path: Path to the source PDF.
        retrieval: Embedding model and local store settings.
        ingest: Chunking settings.
        title: Optional human-readable document title.

    Returns:
        Number of chunks written.

    Raises:
        ValueError: If no text can be extracted from the PDF.
    """
    pages = filter_rule_pages(extract_pages(pdf_path))
    embedder = Embedder.load(
        retrieval.embedding_model,
        batch_size=retrieval.embedding_batch_size,
    )
    chunker = build_chunker(
        embedder.model.tokenizer,
        chunk_size=ingest.chunk_size,
    )
    chunks = chunk_pages(pages, chunker)
    if not chunks:
        raise ValueError(f"No text extracted from {pdf_path}")
    vectors = embedder.encode([chunk.text for chunk in chunks])
    doc_id = str(uuid4())
    document = DocumentRecord(
        doc_id=doc_id,
        title=title.strip() if title and title.strip() else _default_title(pdf_path),
        source_file=pdf_path.name,
        source_path=str(pdf_path.resolve()),
        sha256=sha256(pdf_path.read_bytes()).hexdigest(),
        page_count=len(pages),
        ingested_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    records = [
        ChunkRecord(
            chunk_id=index,
            doc_id=doc_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            text=chunk.text,
            vector=vector,
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    write_store(retrieval.db_path, [document], records)
    return len(records)


def _stored_rulebook_exists(db_path: Path) -> bool:
    """Return whether both rulebook tables exist and contain rows."""
    db = lancedb.connect(db_path)
    tables = set(db.list_tables().tables)
    if TABLE_NAME not in tables or DOCUMENTS_TABLE not in tables:
        return False
    return (
        db.open_table(TABLE_NAME).count_rows() > 0
        and db.open_table(DOCUMENTS_TABLE).count_rows() > 0
    )


def ensure_rulebook_ingested(retrieval: RetrievalSettings, ingest: IngestSettings) -> int:
    """Ingest the configured rulebook when the local store is missing.

    Args:
        retrieval: Local store and embedding settings.
        ingest: PDF path, title, and chunking settings.

    Returns:
        Number of chunks ingested, or 0 when the store already has rows.

    Raises:
        FileNotFoundError: If ingestion is needed but the PDF path does not exist.
    """
    if _stored_rulebook_exists(retrieval.db_path):
        return 0
    pdf_path = ingest.pdf_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"Rulebook PDF not found: {pdf_path}")
    return ingest_pdf(pdf_path, retrieval, ingest, title=ingest.title)
