from pathlib import Path
from typing import Self

import lancedb
import pyarrow as pa
from lancedb.index import FTS
from pydantic import BaseModel, Field, model_validator

from rule_proof.retrieval.embeddings import VECTOR_DIM

TABLE_NAME = "chunks"
DOCUMENTS_TABLE = "documents"


class DocumentRecord(BaseModel):
    """A source document row in the LanceDB documents table.

    Attributes:
        doc_id: Unique document identifier.
        title: Human-readable document title.
        source_file: Original source file name.
        source_path: Resolved path to the source file.
        sha256: SHA-256 digest of the source file.
        page_count: Number of pages in the source document.
        ingested_at: UTC ISO-8601 ingestion timestamp.
    """

    doc_id: str
    title: str
    source_file: str
    source_path: str
    sha256: str
    page_count: int = Field(ge=1)
    ingested_at: str


class ChunkRecord(BaseModel):
    """A row in the LanceDB chunks table.

    Attributes:
        chunk_id: Unique chunk identifier within its document.
        doc_id: Identifier of the source document.
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        text: Chunk text.
        vector: Normalized embedding vector.
    """

    chunk_id: int = Field(ge=0)
    doc_id: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str
    vector: list[float] = Field(min_length=VECTOR_DIM, max_length=VECTOR_DIM)

    @model_validator(mode="after")
    def _check_page_range(self) -> Self:
        """Validate that page_end is not before page_start."""
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


def documents_schema() -> pa.Schema:
    """Return the Arrow schema for the documents table.

    Returns:
        Schema for source document metadata.
    """
    return pa.schema(
        [
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("title", pa.string(), nullable=False),
            pa.field("source_file", pa.string(), nullable=False),
            pa.field("source_path", pa.string(), nullable=False),
            pa.field("sha256", pa.string(), nullable=False),
            pa.field("page_count", pa.int32(), nullable=False),
            pa.field("ingested_at", pa.string(), nullable=False),
        ]
    )


def chunks_schema() -> pa.Schema:
    """Return the Arrow schema for the chunks table.

    Returns:
        Schema matching the minimal chunks table.
    """
    return pa.schema(
        [
            pa.field("chunk_id", pa.int32(), nullable=False),
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("page_start", pa.int32(), nullable=False),
            pa.field("page_end", pa.int32(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM), nullable=False),
        ]
    )


def _create_documents_table(db: lancedb.DBConnection, records: list[DocumentRecord]) -> None:
    rows = [record.model_dump() for record in records]
    db.create_table(DOCUMENTS_TABLE, data=rows, schema=documents_schema(), mode="overwrite")


def _create_chunks_table(db: lancedb.DBConnection, records: list[ChunkRecord]) -> None:
    rows = [record.model_dump() for record in records]
    table = db.create_table(TABLE_NAME, data=rows, schema=chunks_schema(), mode="overwrite")
    table.create_index("text", config=FTS())


def write_documents(db_path: Path, records: list[DocumentRecord]) -> None:
    """Create or overwrite the documents table in LanceDB.

    Args:
        db_path: Local LanceDB directory.
        records: Source document records to write.
    """
    _create_documents_table(lancedb.connect(db_path), records)


def write_chunks(db_path: Path, records: list[ChunkRecord]) -> None:
    """Create or overwrite the chunks table with a full-text index in LanceDB.

    Args:
        db_path: Local LanceDB directory.
        records: Chunk records to write.
    """
    _create_chunks_table(lancedb.connect(db_path), records)


def write_store(
    db_path: Path,
    documents: list[DocumentRecord],
    chunks: list[ChunkRecord],
) -> None:
    """Overwrite the documents and chunks tables, dropping both on failure.

    Args:
        db_path: Local LanceDB directory.
        documents: Source document records to write.
        chunks: Chunk records to write.
    """
    db = lancedb.connect(db_path)
    try:
        _create_chunks_table(db, chunks)
        _create_documents_table(db, documents)
    except pa.ArrowException, OSError, RuntimeError, ValueError:
        db.drop_table(TABLE_NAME, ignore_missing=True)
        db.drop_table(DOCUMENTS_TABLE, ignore_missing=True)
        raise
