from pathlib import Path
from typing import Self

import lancedb
import pyarrow as pa
from lancedb.index import FTS
from pydantic import BaseModel, Field, model_validator

from rule_proof.retrieval.embeddings import VECTOR_DIM

TABLE_NAME = "chunks"
DEFAULT_DB_PATH = Path("data/lancedb")


class ChunkRecord(BaseModel):
    """A row in the LanceDB chunks table.

    Attributes:
        chunk_id: Unique chunk identifier.
        doc_id: Source document identifier.
        chunk_index: Zero-based position of the chunk within its document.
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        source_file: Original source file name.
        text: Chunk text.
        vector: Normalized embedding vector.
    """

    chunk_id: str
    doc_id: str
    chunk_index: int = Field(ge=0)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    source_file: str
    text: str
    vector: list[float] = Field(min_length=VECTOR_DIM, max_length=VECTOR_DIM)

    @model_validator(mode="after")
    def _check_page_range(self) -> Self:
        """Validate that page_end is not before page_start."""
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


def chunks_schema() -> pa.Schema:
    """Return the Arrow schema for the chunks table.

    Returns:
        Schema matching the minimal chunks table.
    """
    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("chunk_index", pa.int32(), nullable=False),
            pa.field("page_start", pa.int32(), nullable=False),
            pa.field("page_end", pa.int32(), nullable=False),
            pa.field("source_file", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM), nullable=False),
        ]
    )


def write_chunks(db_path: Path, records: list[ChunkRecord]) -> None:
    """Create or overwrite the chunks table with a full-text index in LanceDB.

    Args:
        db_path: Local LanceDB directory.
        records: Chunk records to write.
    """
    db = lancedb.connect(db_path)
    rows = [record.model_dump() for record in records]
    table = db.create_table(TABLE_NAME, data=rows, schema=chunks_schema(), mode="overwrite")
    table.create_index("text", config=FTS())
