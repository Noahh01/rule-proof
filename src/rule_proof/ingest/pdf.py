import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_RULE_HEADING = re.compile(r"^\s*RULE\s+\d+\b", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True, slots=True)
class PageText:
    """Plain text extracted from one PDF page.

    Attributes:
        number: One-based page number.
        text: Text extracted from the page.
    """

    number: int
    text: str


def extract_pages(pdf_path: Path) -> list[PageText]:
    """Extract plain text from each PDF page, numbered from 1.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Extracted page texts in document order.
    """
    reader = PdfReader(pdf_path)
    return [
        PageText(number=index + 1, text=page.extract_text() or "")
        for index, page in enumerate(reader.pages)
    ]


def filter_rule_pages(pages: list[PageText]) -> list[PageText]:
    """Drop rulebook front/back matter and renumber the rule pages from 1.

    Rule pages are found by a ``Rule <number>`` heading or running header.
    Pages between the first and last rule page are kept so continuation pages
    without a heading are not lost.

    Args:
        pages: Extracted PDF pages in document order.

    Returns:
        Rule pages renumbered from 1, or the original pages when no rule section is found.
    """
    rule_indexes = [index for index, page in enumerate(pages) if _RULE_HEADING.search(page.text)]
    if not rule_indexes:
        return pages
    first_rule_index = rule_indexes[0]
    last_rule_index = rule_indexes[-1]
    return [
        PageText(number=index, text=page.text)
        for index, page in enumerate(pages[first_rule_index : last_rule_index + 1], start=1)
    ]
