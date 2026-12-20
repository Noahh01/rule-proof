from rule_proof.ingest.pages import join_pages, page_range
from rule_proof.ingest.pdf import PageText


def test_join_pages_records_character_ranges() -> None:
    pages = [PageText(1, "first"), PageText(2, "second")]
    text, spans = join_pages(pages)

    assert text == "first\n\nsecond"
    assert [(s.start, s.end, s.page) for s in spans] == [(0, 5, 1), (7, 13, 2)]
    assert page_range(spans, 0, 5) == (1, 1)
    assert page_range(spans, 0, 13) == (1, 2)
    assert page_range(spans, 7, 13) == (2, 2)
    assert page_range(spans, 6, 8) == (1, 2)
