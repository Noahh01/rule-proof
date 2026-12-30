import re

CITATION_PATTERN = re.compile(
    r"\[([^\[\]\n]+?\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?)\]",
    re.IGNORECASE,
)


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
