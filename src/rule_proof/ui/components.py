import base64
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rule_proof.agents.models import ClipEvidenceFrame

_ACCENT_COLOR = "#6FB6FF"
_NEUTRAL_COLOR = "#93A4B8"

_SVG_OPEN = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true">'
)
_ICON_FLAG = (
    f"{_SVG_OPEN}"
    '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/>'
    '<line x1="4" y1="22" x2="4" y2="15"/></svg>'
)
_ICON_CHECK = f'{_SVG_OPEN}<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>'
_ICON_HELP = (
    f"{_SVG_OPEN}"
    '<circle cx="12" cy="12" r="10"/>'
    '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)
_ICON_MARK = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28" fill="none" '
    'stroke="url(#rp-grad)" stroke-width="2.2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<defs><linearGradient id="rp-grad" x1="2" y1="2" x2="26" y2="26" '
    'gradientUnits="userSpaceOnUse"><stop stop-color="#6FB6FF"/>'
    '<stop offset="1" stop-color="#8B8CFF"/></linearGradient></defs>'
    '<path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9"/>'
    '<path d="M19 4h3.5A1.5 1.5 0 0 1 24 5.5V9"/>'
    '<path d="M24 19v3.5a1.5 1.5 0 0 1-1.5 1.5H19"/>'
    '<path d="M9 24H5.5A1.5 1.5 0 0 1 4 22.5V19"/>'
    '<path d="m9.5 14 3.2 3.2 6-7" stroke-width="2.6"/></svg>'
)

_CITATION_PATTERN = re.compile(
    r"\[([^\[\]\n]+?\.pdf\s+pp?\.\s*\d+(?:\s*[-–]\s*\d+)?)\]",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class VerdictStyle:
    """Visual identity for one verdict label."""

    slug: str
    icon: str
    color: str


VERDICT_STYLES: dict[str, VerdictStyle] = {
    "Penalty": VerdictStyle(slug="penalty", icon=_ICON_FLAG, color="#FF6B6B"),
    "No penalty": VerdictStyle(slug="no-penalty", icon=_ICON_CHECK, color="#4ADE80"),
    "Insufficient evidence": VerdictStyle(slug="insufficient", icon=_ICON_HELP, color="#FBBF24"),
}
_NEUTRAL_STYLE = VerdictStyle(slug="neutral", icon=_ICON_HELP, color=_NEUTRAL_COLOR)


def _svg_img(svg: str, color: str) -> str:
    colored = svg.replace("currentColor", color)
    encoded = base64.b64encode(colored.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="" aria-hidden="true">'


def verdict_style(verdict: str) -> VerdictStyle:
    """Return the visual style for a verdict label.

    Args:
        verdict: Verdict label returned by the workflow.

    Returns:
        Style for the matching verdict, or a neutral fallback.
    """
    return VERDICT_STYLES.get(verdict, _NEUTRAL_STYLE)


def format_timestamp(seconds: float) -> str:
    """Format a frame timestamp for display.

    Args:
        seconds: Time in seconds from clip start.

    Returns:
        Timestamp with two decimal places and an `s` suffix.
    """
    return f"{seconds:.2f}s"


def format_file_size(size_bytes: int) -> str:
    """Format a byte count for compact display.

    Args:
        size_bytes: File size in bytes.

    Returns:
        Human-readable size string.
    """
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{int(size)} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def clip_meta_html(name: str, suffix: str, size_bytes: int) -> str:
    """Render clip filename, format, and size metadata.

    Args:
        name: Clip filename.
        suffix: File extension, with or without leading dot.
        size_bytes: Clip size in bytes.

    Returns:
        Safe HTML fragment.
    """
    extension = suffix.lstrip(".").upper() or "VIDEO"
    return (
        '<div class="rp-clip-meta">'
        f'<span class="rp-clip-meta__name">{html.escape(name, quote=False)}</span>'
        f'<span class="rp-clip-meta__detail">{html.escape(extension, quote=False)}</span>'
        f'<span class="rp-clip-meta__detail">{format_file_size(size_bytes)}</span>'
        "</div>"
    )


def report_markdown(
    *,
    question: str,
    verdict: str,
    reason: str,
    clip_name: str,
    frame_timestamps: Sequence[float],
) -> str:
    """Build a plain markdown report for one finished review.

    Args:
        question: Question that was reviewed.
        verdict: Verdict label returned by the workflow.
        reason: Verdict reasoning text.
        clip_name: Name of the reviewed clip.
        frame_timestamps: Timestamps of selected evidence frames.

    Returns:
        Markdown report text.
    """
    lines = [
        "# rule-proof NFL review",
        "",
        "- Rulebook: NFL rulebook",
        f"- Clip: `{clip_name}`",
        f"- Question: {question}",
        f"- Verdict: **{verdict}**",
        "",
        "## Reasoning",
        "",
        reason.strip(),
    ]
    citations = extract_citations(reason)
    if citations:
        lines.extend(["", "## Cited pages", ""])
        lines.extend(f"- {citation}" for citation in citations)
    if frame_timestamps:
        lines.extend(["", "## Evidence frames", ""])
        lines.extend(f"- {format_timestamp(timestamp)}" for timestamp in frame_timestamps)
    return "\n".join(lines).strip() + "\n"


def extract_citations(text: str) -> tuple[str, ...]:
    """Extract unique rulebook page citations in first-seen order.

    Args:
        text: Verdict reasoning text.

    Returns:
        Citation labels without surrounding brackets.
    """
    seen: dict[str, None] = {}
    for match in _CITATION_PATTERN.finditer(text):
        seen.setdefault(match.group(1), None)
    return tuple(seen)


def _render_inline_citations(text: str) -> str:
    parts: list[str] = []
    last = 0
    for match in _CITATION_PATTERN.finditer(text):
        parts.append(html.escape(text[last : match.start()], quote=False))
        citation = html.escape(match.group(0), quote=False)
        parts.append(f'<span class="rp-citation">{citation}</span>')
        last = match.end()
    parts.append(html.escape(text[last:], quote=False))
    return "".join(parts).replace("\n", "<br>")


def reason_html(reason: str) -> str:
    """Render verdict reasoning as safe HTML with styled citation chips.

    Args:
        reason: Verdict reasoning text.

    Returns:
        Safe HTML fragment for the reasoning panel.
    """
    paragraphs = [part.strip() for part in reason.split("\n\n") if part.strip()]
    if not paragraphs:
        paragraphs = ["No reasoning was returned."]
    body = "".join(f"<p>{_render_inline_citations(paragraph)}</p>" for paragraph in paragraphs)
    return f'<div class="rp-reason">{body}</div>'


def citations_html(citations: Sequence[str]) -> str:
    """Render a summary row of cited rulebook pages.

    Args:
        citations: Citation labels without surrounding brackets.

    Returns:
        Safe HTML fragment, or an empty string when there are no citations.
    """
    if not citations:
        return ""
    chips = "".join(
        f'<span class="rp-citation">[{html.escape(citation, quote=False)}]</span>'
        for citation in citations
    )
    return (
        '<div class="rp-sources">'
        '<span class="rp-sources__label">Cited pages</span>'
        f'<div class="rp-sources__chips">{chips}</div>'
        "</div>"
    )


def rule_panel_html(reason: str) -> str:
    """Render the reasoning panel with inline and summary citations.

    Args:
        reason: Verdict reasoning text.

    Returns:
        Safe HTML fragment.
    """
    citations = extract_citations(reason)
    return (
        f'<section class="rp-rule-panel">{reason_html(reason)}{citations_html(citations)}</section>'
    )


def brand_html(*, meta: str = "", version: str = "") -> str:
    """Return the top brand bar markup.

    Args:
        meta: Optional short context label shown beside the brand.
        version: Optional app version shown as a subtle badge.

    Returns:
        Safe HTML fragment.
    """
    meta_html = (
        f'<span class="rp-brand__meta">{html.escape(meta, quote=False)}</span>' if meta else ""
    )
    version_html = (
        f'<span class="rp-version">v{html.escape(version, quote=False)}</span>' if version else ""
    )
    mark = _svg_img(_ICON_MARK, _ACCENT_COLOR)
    return (
        '<header class="rp-topbar">'
        f'<div class="rp-brand"><span class="rp-brand__mark">{mark}</span>'
        "<span>rule-proof</span></div>"
        f"{meta_html}{version_html}</header>"
    )


def hero_html() -> str:
    """Return the landing-page hero markup.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<section class="rp-hero">'
        "<h1>Review the clip.<br>Check the rulebook.</h1>"
        '<p class="rp-hero__sub">Upload a clip and pick a question. rule-proof samples '
        "evidence frames, observes the visible facts, retrieves relevant NFL rulebook passages, "
        "and returns a cited verdict. Currently scoped to the NFL rulebook.</p>"
        '<ul class="rp-hero__points">'
        '<li class="rp-point rp-point--blue">Evidence frames sampled across the clip</li>'
        '<li class="rp-point rp-point--violet">NFL rulebook passages retrieved</li>'
        '<li class="rp-point rp-point--brass">Verdicts cite supporting pages</li>'
        "</ul></section>"
    )


def step_header_html(number: str, title: str, description: str) -> str:
    """Render a numbered step header for the review flow.

    Args:
        number: Two-digit step number.
        title: Short step title.
        description: One-line explanation of the step.

    Returns:
        Safe HTML fragment.
    """
    step_number = html.escape(number, quote=False)
    return (
        '<div class="rp-step">'
        f'<span class="rp-step__num">{step_number}</span>'
        "<div>"
        f'<h2 class="rp-step__title">{html.escape(title, quote=False)}</h2>'
        f'<p class="rp-step__desc">{html.escape(description, quote=False)}</p>'
        "</div></div>"
    )


def divider_html() -> str:
    """Return a subtle section divider.

    Returns:
        Safe HTML fragment.
    """
    return '<hr class="rp-divider">'


def section_header_html(title: str, detail: str = "") -> str:
    """Render a results-section header with optional count/detail text.

    Args:
        title: Section heading.
        detail: Optional short detail shown on the right.

    Returns:
        Safe HTML fragment.
    """
    detail_html = (
        f'<span class="rp-section-head__detail">{html.escape(detail, quote=False)}</span>'
        if detail
        else ""
    )
    return (
        '<div class="rp-section-head">'
        f"<h2>{html.escape(title, quote=False)}</h2>{detail_html}</div>"
    )


def verdict_html(verdict: str, question: str) -> str:
    """Render the color-mapped verdict call panel.

    Args:
        verdict: Verdict label returned by the workflow.
        question: Question that was reviewed.

    Returns:
        Safe HTML fragment.
    """
    style = verdict_style(verdict)
    label = html.escape(verdict, quote=False)
    question_text = html.escape(question, quote=False)
    icon = _svg_img(style.icon, style.color)
    return (
        f'<section class="rp-verdict rp-verdict--{style.slug}">'
        f'<div class="rp-verdict__icon">{icon}</div>'
        "<div>"
        f'<div class="rp-verdict__label">{label}</div>'
        f'<div class="rp-verdict__question">Question: {question_text}</div>'
        "</div></section>"
    )


def gallery_html(frames: Sequence[ClipEvidenceFrame]) -> str:
    """Render selected evidence frames as a thumbnail gallery.

    Args:
        frames: Evidence frames with timestamps and data URLs.

    Returns:
        Safe HTML fragment.
    """
    if not frames:
        return (
            '<div class="rp-callout"><strong>No evidence frames</strong>'
            "<p>No frames were selected for this clip.</p></div>"
        )
    items: list[str] = []
    for frame in frames:
        timestamp = format_timestamp(frame.timestamp)
        alt = html.escape(f"Selected clip frame at {timestamp}", quote=False)
        items.append(
            '<figure class="rp-frame">'
            f'<img src="{frame.data_url}" alt="{alt}" loading="lazy">'
            f'<figcaption class="rp-frame__time">{timestamp}</figcaption>'
            "</figure>"
        )
    return f'<div class="rp-gallery">{"".join(items)}</div>'


def error_html(message: str, *, title: str = "Review could not run") -> str:
    """Render a styled error callout.

    Args:
        message: User-facing error message.
        title: Short callout heading.

    Returns:
        Safe HTML fragment.
    """
    heading = html.escape(title, quote=False)
    body = html.escape(message, quote=False)
    return (
        f'<div class="rp-callout rp-callout--error"><strong>{heading}</strong><p>{body}</p></div>'
    )
