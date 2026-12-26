import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from rule_proof.ingest.chunking import build_chunker, chunk_pages
from rule_proof.ingest.pdf import extract_pages
from rule_proof.retrieval.embeddings import Embedder
from rule_proof.services.storage import ChunkRecord, DocumentRecord, write_chunks, write_documents
from rule_proof.settings import Settings


def _default_title(pdf_path: Path) -> str:
    """Build a readable fallback title from the PDF filename stem."""
    return re.sub(r"[-_\s]+", " ", pdf_path.stem).strip()


def ingest_pdf(pdf_path: Path, settings: Settings, *, title: str | None = None) -> int:
    """Ingest a PDF into the local LanceDB document and chunk tables and return the chunk count.

    Args:
        pdf_path: Path to the source PDF.
        settings: Application settings for embedding, chunking, and storage.
        title: Optional human-readable document title.

    Returns:
        Number of chunks written.

    Raises:
        ValueError: If no text can be extracted from the PDF.
    """
    pages = extract_pages(pdf_path)
    embedder = Embedder.load(settings.retrieval.embedding_model)
    chunker = build_chunker(
        embedder.model.tokenizer,
        chunk_size=settings.ingest.chunk_size,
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
    write_documents(settings.retrieval.db_path, [document])
    write_chunks(settings.retrieval.db_path, records)
    return len(records)
