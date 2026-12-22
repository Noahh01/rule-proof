from pathlib import Path

from rule_proof.ingest.chunking import DEFAULT_CHUNK_SIZE, build_chunker, chunk_pages
from rule_proof.ingest.pdf import extract_pages
from rule_proof.retrieval.embeddings import Embedder
from rule_proof.services.storage import DEFAULT_DB_PATH, ChunkRecord, write_chunks


def ingest_pdf(
    pdf_path: Path,
    db_path: Path = DEFAULT_DB_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> int:
    """Ingest a PDF into the local LanceDB chunks table and return the chunk count.

    Args:
        pdf_path: Path to the source PDF.
        db_path: Local LanceDB directory.
        chunk_size: Maximum number of tokens per chunk.

    Returns:
        Number of chunks written.

    Raises:
        ValueError: If no text can be extracted from the PDF.
    """
    pages = extract_pages(pdf_path)
    embedder = Embedder.load()
    chunker = build_chunker(embedder.model.tokenizer, chunk_size=chunk_size)
    chunks = chunk_pages(pages, chunker)
    if not chunks:
        raise ValueError(f"No text extracted from {pdf_path}")
    vectors = embedder.encode([chunk.text for chunk in chunks])
    doc_id = pdf_path.stem
    source_file = pdf_path.name
    records = [
        ChunkRecord(
            chunk_id=f"{doc_id}-{index:05d}",
            doc_id=doc_id,
            chunk_index=index,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            source_file=source_file,
            text=chunk.text,
            vector=vector,
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]
    write_chunks(db_path, records)
    return len(records)
