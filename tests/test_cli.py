from rule_proof.cli import _format_text, _render_results
from rule_proof.query import SearchHit


def test_format_text_joins_pdf_lines_and_keeps_paragraphs() -> None:
    result = _format_text("line one\nline two\n\nsecond para\n", width=40)

    assert result == "line one line two\n\nsecond para"


def test_format_text_wraps_long_lines() -> None:
    result = _format_text("word " * 20, width=20)

    assert all(len(line) <= 20 for line in result.splitlines())


def test_render_results_shows_table_and_chunk_details() -> None:
    hit = SearchHit(
        chunk_id="chunk-1",
        doc_id="doc",
        chunk_index=0,
        page_start=4,
        page_end=5,
        source_file="doc.pdf",
        text="rule text",
        relevance_score=0.5,
    )

    output = _render_results([hit], width=100)

    assert "Context (1 chunks)" in output
    assert "Chunk ID" in output
    assert "Source" in output
    assert "Pages" in output
    assert "Relevance" in output
    assert "chunk-1" in output
    assert "doc.pdf" in output
    assert "4-5" in output
    assert "0.5000" in output
    assert "1. chunk-1" in output
    assert "rule text" in output


def test_render_results_marks_neighbor() -> None:
    hit = SearchHit(
        chunk_id="chunk-2",
        doc_id="doc",
        chunk_index=1,
        page_start=4,
        page_end=4,
        source_file="doc.pdf",
        text="neighbor text",
        relevance_score=0.0,
        is_neighbor=True,
    )

    output = _render_results([hit], width=100)

    assert "neighbor" in output
    assert "1. chunk-2 (doc.pdf) [neighbor]" in output
