from rule_proof.ingest.pdf import PageText, filter_rule_pages


def test_filter_rule_pages_drops_front_and_back_matter() -> None:
    pages = [
        PageText(1, "2026 OFFICIAL PLAYING RULES"),
        PageText(2, "ORDER OF THE RULES\nRule Page\n1 The Field 1\n2 The Ball 2"),
        PageText(3, "RULE 1 THE FIELD\nRule text"),
        PageText(4, "Continuation text without a heading"),
        PageText(5, "RULE 2 THE BALL\nRule text"),
        PageText(6, "Distance Penalties\nPenalty text"),
        PageText(7, "TABLE OF FOUL CODES"),
    ]

    filtered = filter_rule_pages(pages)

    assert [page.number for page in filtered] == [1, 2, 3]
    assert [page.text for page in filtered] == [pages[2].text, pages[3].text, pages[4].text]


def test_filter_rule_pages_keeps_non_rule_documents() -> None:
    pages = [PageText(1, "Some other document"), PageText(2, "More text")]

    assert filter_rule_pages(pages) == pages
