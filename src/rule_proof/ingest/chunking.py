from dataclasses import dataclass

from chonkie import RecursiveChunker
from transformers import PreTrainedTokenizerBase

from rule_proof.ingest.pages import join_pages, page_range
from rule_proof.ingest.pdf import PageText

DEFAULT_CHUNK_SIZE = 512


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A chunk of document text with its inclusive page range.

    Attributes:
        page_start: One-based page where the chunk starts.
        page_end: One-based page where the chunk ends.
        text: Chunk text.
    """

    page_start: int
    page_end: int
    text: str


def build_chunker(
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> RecursiveChunker:
    """Build a token-budgeted recursive chunker using the embedding tokenizer.

    Args:
        tokenizer: Tokenizer used to measure chunk size in model tokens.
        chunk_size: Maximum number of tokens per chunk.

    Returns:
        Configured recursive chunker.
    """
    return RecursiveChunker(tokenizer=tokenizer, chunk_size=chunk_size)


def chunk_pages(pages: list[PageText], chunker: RecursiveChunker) -> list[TextChunk]:
    """Chunk the full PDF text globally, attributing each chunk to its page range.

    Args:
        pages: Page texts in document order.
        chunker: Chunker used to split the joined document text.

    Returns:
        Chunks in document order.
    """
    text, spans = join_pages(pages)
    if not spans:
        return []
    chunks: list[TextChunk] = []
    for chunk in chunker.chunk(text):
        stripped = chunk.text.strip()
        if not stripped:
            continue
        leading = len(chunk.text) - len(chunk.text.lstrip())
        start = chunk.start_index + leading
        page_start, page_end = page_range(spans, start, start + len(stripped))
        chunks.append(TextChunk(page_start=page_start, page_end=page_end, text=stripped))
    return chunks
