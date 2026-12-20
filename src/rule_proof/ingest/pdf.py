from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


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
