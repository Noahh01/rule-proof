from dataclasses import dataclass

from rule_proof.ingest.pdf import PageText


@dataclass(frozen=True, slots=True)
class PageSpan:
    """Character offset range occupied by a page in the joined document text.

    Attributes:
        start: Inclusive start character offset.
        end: Exclusive end character offset.
        page: One-based page number.
    """

    start: int
    end: int
    page: int


def join_pages(pages: list[PageText]) -> tuple[str, list[PageSpan]]:
    """Join pages into one text stream and record each page's character range.

    Args:
        pages: Page texts in document order.

    Returns:
        The joined text and the corresponding page spans.
    """
    parts: list[str] = []
    spans: list[PageSpan] = []
    offset = 0
    for page in pages:
        if parts:
            parts.append("\n\n")
            offset += 2
        start = offset
        parts.append(page.text)
        offset += len(page.text)
        spans.append(PageSpan(start=start, end=offset, page=page.number))
    return "".join(parts), spans


def page_at(spans: list[PageSpan], offset: int) -> int:
    """Return the page that starts at or before a character offset.

    Args:
        spans: Page spans in document order.
        offset: Character offset in the joined document text.

    Returns:
        One-based page number for the offset.
    """
    page = spans[0].page
    for span in spans:
        if span.start > offset:
            break
        page = span.page
    return page


def page_range(spans: list[PageSpan], start: int, end: int) -> tuple[int, int]:
    """Return the inclusive first and last pages covered by a character range.

    Args:
        spans: Page spans in document order.
        start: Inclusive start character offset.
        end: Exclusive end character offset.

    Returns:
        Inclusive first and last page numbers covering the range.
    """
    return page_at(spans, start), page_at(spans, max(start, end - 1))
