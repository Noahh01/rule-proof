import re
from collections.abc import Iterable
from dataclasses import dataclass

CITATION_PATTERN = re.compile(
    r"\[([^\[\]\n]+?\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?)\]",
    re.IGNORECASE,
)
_PAGE_RANGE_PATTERN = re.compile(
    r"\bpp?\.\s*(\d+)(?:\s*[-–]\s*(\d+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CitationScore:
    """Page-level citation quality for one answer or verdict reason.

    Attributes:
        cited_pages: Sorted pages covered by extracted citations.
        expected_pages: Sorted pages that should be cited.
        precision: Fraction of cited pages that are expected or related.
        recall: Fraction of expected pages that are cited.
        invalid_pages: Cited pages outside the supplied valid page set.
        has_citations: Whether any citation was extracted.
    """

    cited_pages: tuple[int, ...]
    expected_pages: tuple[int, ...]
    precision: float
    recall: float
    invalid_pages: tuple[int, ...]
    has_citations: bool


def extract_citations(text: str) -> tuple[str, ...]:
    """Extract unique rulebook page citations in first-seen order.

    Args:
        text: Verdict reasoning or answer text.

    Returns:
        Citation labels without surrounding brackets.
    """
    seen: dict[str, None] = {}
    for match in CITATION_PATTERN.finditer(text):
        seen.setdefault(match.group(1), None)
    return tuple(seen)


def citation_pages(text: str) -> tuple[int, ...]:
    """Extract sorted page numbers covered by citations in text.

    Args:
        text: Verdict reasoning or answer text.

    Returns:
        Sorted unique page numbers, expanding page ranges.
    """
    pages: set[int] = set()
    for match in CITATION_PATTERN.finditer(text):
        label = match.group(1)
        for range_match in _PAGE_RANGE_PATTERN.finditer(label):
            start = int(range_match.group(1))
            end = int(range_match.group(2) or start)
            if end < start:
                start, end = end, start
            pages.update(range(start, end + 1))
    return tuple(sorted(pages))


def score_citations(
    text: str,
    expected_pages: Iterable[int],
    related_pages: Iterable[int] = (),
    *,
    valid_pages: Iterable[int] | None = None,
) -> CitationScore:
    """Score page-level citation precision, recall, and validity.

    Args:
        text: Verdict reasoning or answer text.
        expected_pages: Pages that must be cited.
        related_pages: Optional supporting pages accepted by precision.
        valid_pages: Optional corpus page numbers for invalid-page detection.

    Returns:
        Citation metrics for the text.
    """
    cited = set(citation_pages(text))
    expected = set(expected_pages)
    relevant = expected | set(related_pages)
    precision = len(cited & relevant) / len(cited) if cited else 0.0
    recall = len(expected & cited) / len(expected) if expected else 0.0
    invalid = tuple(sorted(cited - set(valid_pages))) if valid_pages is not None else ()
    return CitationScore(
        cited_pages=tuple(sorted(cited)),
        expected_pages=tuple(sorted(expected)),
        precision=precision,
        recall=recall,
        invalid_pages=invalid,
        has_citations=bool(cited),
    )
