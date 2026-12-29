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
_ICON_PLAY = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" aria-hidden="true">'
    '<defs><linearGradient id="rp-play" x1="8" y1="6" x2="18" y2="18" '
    'gradientUnits="userSpaceOnUse"><stop stop-color="#9AD4FF"/>'
    '<stop offset="1" stop-color="#A9AAFF"/></linearGradient></defs>'
    '<path d="M9.2 6.6v10.8a.75.75 0 0 0 1.14.64l8.7-5.4a.75.75 0 0 0 0-1.28'
    'l-8.7-5.4a.75.75 0 0 0-1.14.64Z" fill="url(#rp-play)"/></svg>'
)
_ICON_EXPAND = (
    f"{_SVG_OPEN}"
    '<path d="M15 3h6v6"/><path d="M9 21H3v-6"/>'
    '<path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>'
)
_ICON_CLOSE = f'{_SVG_OPEN}<path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>'

_CITATION_PATTERN = re.compile(
    r"\[([^\[\]\n]+?\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?)\]",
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


_REPORT_CSS = """
:root {
  --canvas: #07111f;
  --surface: #0e1a2c;
  --line: #223654;
  --text: #f2f6fc;
  --muted: #93a8c2;
  --brass: #e8c468;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background:
    radial-gradient(800px 420px at 82% -8%, rgba(139, 140, 255, 0.16), transparent 62%),
    var(--canvas);
  color: var(--text);
  font-family: "Geist", ui-sans-serif, system-ui, -apple-system, sans-serif;
  line-height: 1.5;
}
.report { max-width: 860px; margin: 0 auto; padding: 40px 24px 64px; }
.rp-topbar { display: flex; align-items: center; gap: 12px; padding-bottom: 18px; }
.rp-brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 16px;
  font-weight: 750;
}
.rp-brand__mark img { display: block; width: 30px; height: 30px; }
.rp-brand__meta { color: var(--muted); font-size: 13px; }
.rp-version {
  padding: 3px 7px;
  border: 1px solid rgba(139, 140, 255, 0.32);
  border-radius: 6px;
  background: rgba(139, 140, 255, 0.08);
  color: #b9c9ff;
  font: 11px ui-monospace, monospace;
}
.rp-verdict {
  --rp-verdict-accent: #93a8c2;
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 20px;
  margin: 14px 0 30px;
  padding: 24px 26px;
  border: 1px solid color-mix(in srgb, var(--rp-verdict-accent) 35%, transparent);
  border-left: 6px solid var(--rp-verdict-accent);
  border-radius: 14px;
  background:
    linear-gradient(115deg, color-mix(in srgb, var(--rp-verdict-accent) 16%, transparent),
      rgba(139, 140, 255, 0.06) 55%, transparent 78%),
    var(--surface);
}
.rp-verdict--penalty { --rp-verdict-accent: #ff6b6b; }
.rp-verdict--no-penalty { --rp-verdict-accent: #4ade80; }
.rp-verdict--insufficient { --rp-verdict-accent: #fbbf24; }
.rp-verdict__icon {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 56px;
  height: 56px;
  border-radius: 12px;
  background: color-mix(in srgb, var(--rp-verdict-accent) 15%, transparent);
}
.rp-verdict__icon img { display: block; width: 29px; height: 29px; }
.rp-verdict__label {
  margin: 0 0 6px;
  font-size: 48px;
  font-weight: 800;
  line-height: 0.95;
  letter-spacing: -0.05em;
}
.rp-verdict__question { color: var(--muted); font-size: 14px; }
.section-title {
  margin: 28px 0 12px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--line);
  font-size: 20px;
  font-weight: 750;
  letter-spacing: -0.02em;
}
.rp-rule-panel {
  padding: 20px 22px;
  border: 1px solid var(--line);
  border-radius: 13px;
  background: var(--surface);
}
.rp-reason p { margin: 0 0 12px; font-size: 15px; line-height: 1.7; }
.rp-reason p:last-child { margin-bottom: 0; }
.rp-citation {
  display: inline;
  padding: 1px 6px;
  border: 1px solid rgba(232, 196, 104, 0.32);
  border-radius: 5px;
  background: rgba(232, 196, 104, 0.1);
  color: #f2e3b7;
  font: 500 0.84em ui-monospace, monospace;
  white-space: nowrap;
}
.rp-sources {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--line);
}
.rp-sources__label { color: var(--muted); font-size: 12px; font-weight: 600; }
.rp-sources__chips { display: flex; flex-wrap: wrap; gap: 6px; }
.meta-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 14px; font-size: 13px; }
.meta-chip {
  padding: 2px 7px;
  border: 1px solid #31496b;
  border-radius: 5px;
  color: var(--muted);
  font: 11px ui-monospace, monospace;
}
.frames { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 12px; }
.frame {
  position: relative;
  margin: 0;
  overflow: hidden;
  aspect-ratio: 16 / 9;
  border: 1px solid rgba(111, 182, 255, 0.18);
  border-radius: 10px;
  background: var(--surface);
  break-inside: avoid;
}
.frame img { display: block; width: 100%; height: 100%; object-fit: cover; }
.frame figcaption {
  position: absolute;
  left: 8px;
  bottom: 8px;
  padding: 2px 6px;
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 5px;
  background: rgba(5, 11, 22, 0.84);
  color: var(--text);
  font: 600 11px ui-monospace, monospace;
}
.empty { color: var(--muted); font-size: 13px; }
.footer { margin-top: 36px; color: var(--muted); font-size: 12px; }
@media print {
  body { background: #fff; color: #111; }
  .report { max-width: none; padding: 0; }
  .rp-verdict, .rp-rule-panel { background: #fff; border-color: #bbb; color: #111; }
  .rp-verdict__question, .rp-reason p, .rp-sources__label, .meta-chip, .footer { color: #333; }
  .rp-citation { background: #f3f3f3; border-color: #aaa; color: #111; }
}
"""


def report_html(
    *,
    question: str,
    verdict: str,
    reason: str,
    clip_name: str,
    frames: Sequence[ClipEvidenceFrame],
    version: str = "",
) -> str:
    """Build a self-contained HTML report for one finished review.

    Args:
        question: Question that was reviewed.
        verdict: Verdict label returned by the workflow.
        reason: Verdict reasoning text.
        clip_name: Name of the reviewed clip.
        frames: Evidence frames to embed in the report.
        version: App version shown in the footer.

    Returns:
        Complete HTML document text.
    """
    escaped_clip = html.escape(clip_name, quote=False)
    frame_items: list[str] = []
    for frame in frames:
        timestamp = format_timestamp(frame.timestamp)
        alt = html.escape(f"Selected clip frame at {timestamp}", quote=False)
        frame_items.append(
            '<figure class="frame">'
            f'<img src="{frame.data_url}" alt="{alt}">'
            f"<figcaption>{timestamp}</figcaption>"
            "</figure>"
        )
    frames_html = (
        f'<div class="frames">{"".join(frame_items)}</div>'
        if frame_items
        else '<p class="empty">No evidence frames were returned for this clip.</p>'
    )
    footer = (
        f"Generated with rule-proof v{html.escape(version, quote=False)}"
        if version
        else "Generated with rule-proof"
    )
    return (
        "<!doctype html>"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>rule-proof NFL review — {escaped_clip}</title>"
        f"<style>{_REPORT_CSS}</style></head>"
        '<body><main class="report">'
        f"{brand_html(meta='NFL rulebook review', version=version)}"
        f"{verdict_html(verdict, question)}"
        '<h2 class="section-title">Reasoning</h2>'
        f"{rule_panel_html(reason)}"
        '<h2 class="section-title">Evidence</h2>'
        f'<div class="meta-row"><span class="meta-chip">{escaped_clip}</span>'
        '<span class="meta-chip">NFL rulebook</span></div>'
        f"{frames_html}"
        f'<p class="footer">{footer}</p>'
        "</main></body></html>"
    )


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


def rule_expert_hero_html() -> str:
    """Return the rule-expert chat hero markup.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<section class="rp-hero rp-hero--expert">'
        "<h1>Ask the rulebook.<br>Get the citation.</h1>"
        '<p class="rp-hero__sub">Chat with a rule expert grounded in the ingested NFL '
        "rulebook. Ask about a definition, penalty, or exception and get a direct answer "
        "with supporting rulebook pages.</p>"
        '<ul class="rp-hero__points">'
        '<li class="rp-point rp-point--blue">Answers grounded in retrieved rulebook text</li>'
        '<li class="rp-point rp-point--violet">Citations point to the supporting pages</li>'
        '<li class="rp-point rp-point--brass">Memory stays with the current chat only</li>'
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


def carousel_html(frames: Sequence[ClipEvidenceFrame]) -> str:
    """Render sampled evidence frames as a horizontal snap carousel.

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
    expand_icon = _svg_img(_ICON_EXPAND, "#f2f6fc")
    close_icon = _svg_img(_ICON_CLOSE, "#f2f6fc")
    items: list[str] = []
    for index, frame in enumerate(frames):
        timestamp = format_timestamp(frame.timestamp)
        alt = html.escape(f"Selected clip frame at {timestamp}", quote=False)
        items.append(
            '<div class="rp-frame-group">'
            '<input class="rp-frame__radio" type="radio" name="rp-frame-select" '
            f'id="rp-frame-{index}" aria-label="Enlarge frame at {timestamp}">'
            f'<label class="rp-frame" for="rp-frame-{index}">'
            f'<img src="{frame.data_url}" alt="{alt}" loading="lazy">'
            f'<span class="rp-frame__time">{timestamp}</span>'
            f'<span class="rp-frame__expand" aria-hidden="true">{expand_icon}</span>'
            "</label>"
            f'<div class="rp-lightbox" role="dialog" aria-label="Frame at {timestamp}">'
            '<label class="rp-lightbox__backdrop" for="rp-frame-close" '
            'aria-label="Close enlarged frame"></label>'
            '<figure class="rp-lightbox__panel">'
            f'<img src="{frame.data_url}" alt="{alt}">'
            f"<figcaption>Frame at {timestamp}</figcaption>"
            '<label class="rp-lightbox__close" for="rp-frame-close" '
            f'aria-label="Close enlarged frame">{close_icon}</label>'
            "</figure></div></div>"
        )
    return (
        '<div class="rp-carousel" role="region" aria-label="Sampled evidence frames">'
        '<input class="rp-frame__close" type="radio" name="rp-frame-select" '
        'id="rp-frame-close" checked>'
        f'<div class="rp-carousel__track">{"".join(items)}</div></div>'
    )


def loading_html(*, clip_name: str = "", question: str = "") -> str:
    """Render the animated review-in-progress panel.

    Args:
        clip_name: Optional clip filename shown as review context.
        question: Optional review question shown as review context.

    Returns:
        Safe HTML fragment.
    """
    context_parts: list[str] = []
    if clip_name:
        escaped_name = html.escape(clip_name, quote=True)
        context_parts.append(
            '<span class="rp-loading__ctx">'
            '<span class="rp-loading__ctx-label">Clip</span>'
            f'<span class="rp-loading__chip" title="{escaped_name}">'
            f"{html.escape(clip_name, quote=False)}</span>"
            "</span>"
        )
    if question:
        context_parts.append(
            '<span class="rp-loading__ctx rp-loading__ctx--question">'
            '<span class="rp-loading__ctx-label">Question</span>'
            f'<span class="rp-loading__question">{html.escape(question, quote=False)}</span>'
            "</span>"
        )
    context = (
        f'<div class="rp-loading__context">{"".join(context_parts)}</div>' if context_parts else ""
    )
    return (
        '<section class="rp-loading" role="status" aria-live="polite">'
        '<div class="rp-loading__eyebrow">'
        '<span class="rp-loading__pulse" aria-hidden="true"></span>'
        "Review in progress"
        "</div>"
        '<div class="rp-loading__spinner" aria-hidden="true">'
        f'<span class="rp-loading__spinner-core">{_svg_img(_ICON_PLAY, _ACCENT_COLOR)}</span>'
        "</div>"
        '<div class="rp-loading__head">'
        '<h2 class="rp-loading__title">Reviewing the clip</h2>'
        '<span class="rp-loading__elapsed" aria-hidden="true">0s elapsed</span>'
        "</div>"
        '<p class="rp-loading__lead">Sampling evidence frames, observing the clip, checking '
        "the NFL rulebook, and writing the verdict. This can take a minute.</p>"
        f"{context}"
        '<ol class="rp-loading__stages" aria-hidden="true">'
        '<li style="--rp-stage: 0"><span class="rp-loading__stage-num">01</span>'
        "Sampling frames</li>"
        '<li style="--rp-stage: 1"><span class="rp-loading__stage-num">02</span>'
        "Observing the clip</li>"
        '<li style="--rp-stage: 2"><span class="rp-loading__stage-num">03</span>'
        "Checking the rulebook</li>"
        '<li style="--rp-stage: 3"><span class="rp-loading__stage-num">04</span>'
        "Writing the verdict</li>"
        "</ol>"
        '<div class="rp-loading__bar" aria-hidden="true"><span></span></div>'
        '<p class="rp-loading__hint">You can leave this tab open. The report will appear here '
        "as soon as the review finishes.</p>"
        "</section>"
        "<script>"
        "(function () {"
        'const loading = document.querySelector(".rp-loading");'
        'requestAnimationFrame(() => loading?.scrollIntoView({ behavior: "smooth", '
        'block: "center" }));'
        'const elapsed = document.querySelector(".rp-loading__elapsed");'
        "const started = Date.now();"
        "const timer = setInterval(() => {"
        "if (!elapsed || !document.body.contains(elapsed)) {"
        "clearInterval(timer);"
        "return;"
        "}"
        'elapsed.textContent = Math.floor((Date.now() - started) / 1000) + "s elapsed";'
        "}, 1000);"
        "})();"
        "</script>"
    )


def scroll_to_top_html() -> str:
    """Return a script that scrolls the view back to the top.

    Returns:
        HTML script fragment.
    """
    return (
        "<script>"
        "(function () {"
        "const reset = () => {"
        'const target = document.querySelector(".rp-topbar")'
        '|| document.querySelector(".st-key-page");'
        'target?.scrollIntoView({ block: "start", behavior: "auto" });'
        "let node = target ? target.parentElement : null;"
        "while (node) {"
        "if (node.scrollHeight > node.clientHeight) node.scrollTop = 0;"
        "node = node.parentElement;"
        "}"
        "window.scrollTo(0, 0);"
        "};"
        "reset();"
        "requestAnimationFrame(reset);"
        "setTimeout(reset, 150);"
        "setTimeout(reset, 400);"
        "})();"
        "</script>"
    )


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
