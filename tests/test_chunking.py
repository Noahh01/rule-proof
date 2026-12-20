from chonkie import RecursiveChunker

from rule_proof.ingest.chunking import chunk_pages
from rule_proof.ingest.pdf import PageText


def test_chunk_pages_chunks_globally_with_page_ranges() -> None:
    pages = [
        PageText(1, "alpha beta gamma delta epsilon zeta eta theta iota kappa"),
        PageText(2, "lambda mu nu xi omicron pi rho sigma tau upsilon"),
    ]
    chunker = RecursiveChunker(tokenizer="character", chunk_size=40)

    chunks = chunk_pages(pages, chunker)

    assert len(chunks) > 1
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
    assert all(1 <= chunk.page_start <= chunk.page_end <= 2 for chunk in chunks)
    assert (
        " ".join(chunk.text for chunk in chunks).split()
        == (pages[0].text + " " + pages[1].text).split()
    )


def test_chunk_pages_returns_empty_without_pages() -> None:
    chunker = RecursiveChunker(tokenizer="character", chunk_size=40)

    assert chunk_pages([], chunker) == []
