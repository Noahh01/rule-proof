import base64
import html
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rule_proof.agents.models import ClipEvidenceFrame
from rule_proof.ui.citations import CITATION_PATTERN as _CITATION_PATTERN
from rule_proof.ui.citations import extract_citations

_INK = "#161616"
_MUTED = "#6E6A60"
_FLAG = "#D9A521"
_RED = "#C5453B"
_GREEN = "#1F6B4F"

_SVG_OPEN = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
)
_ICON_MARK = (
    f"{_SVG_OPEN}"
    '<path d="M5 4h11a2 2 0 0 1 2 2v14H7a2 2 0 0 1-2-2z"/>'
    '<path d="M5 17a2 2 0 0 1 2-2h11"/>'
    '<path d="m9 8 2 2 4-4"/></svg>'
)
_ICON_FLAG = (
    f"{_SVG_OPEN}"
    '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/>'
    '<line x1="4" y1="22" x2="4" y2="15"/></svg>'
)
_ICON_CHECK = f'{_SVG_OPEN}<circle cx="12" cy="12" r="9"/><path d="m8.5 12 2.5 2.5 4.5-5"/></svg>'
_ICON_HELP = (
    f"{_SVG_OPEN}"
    '<circle cx="12" cy="12" r="9"/>'
    '<path d="M9.5 9.5a2.5 2.5 0 0 1 4.8.9c0 1.7-2.3 2.3-2.3 3.6"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)
_ICON_BALL = (
    f"{_SVG_OPEN}"
    '<path d="M3.5 12c2.6-4.8 14.4-4.8 17 0-2.6 4.8-14.4 4.8-17 0Z"/>'
    '<path d="M9 12h6"/><path d="M11 10v4"/><path d="M13 10v4"/></svg>'
)
_ICON_BALL_OFF = (
    f"{_SVG_OPEN}"
    '<path d="M3.5 12c2.6-4.8 14.4-4.8 17 0-2.6 4.8-14.4 4.8-17 0Z"/>'
    '<path d="m4 20 16-16"/></svg>'
)
_ICON_CATCH = f'{_SVG_OPEN}<path d="M12 4v10"/><path d="m8 10 4 4 4-4"/><path d="M5 20h14"/></svg>'
_ICON_INCOMPLETE = (
    f'{_SVG_OPEN}<path d="M4 7h9"/><path d="m9 3 4 4-4 4"/>'
    '<path d="m15 14 5 5"/><path d="m20 14-5 5"/></svg>'
)
_ICON_FUMBLE = (
    f'{_SVG_OPEN}<circle cx="12" cy="12" r="3.5"/>'
    '<path d="M19.5 12a7.5 7.5 0 0 1-12.8 5.3"/>'
    '<path d="m3.5 15 3.4 2.4 2.4-3.4"/></svg>'
)
_ICON_NO_FUMBLE = f'{_SVG_OPEN}<circle cx="12" cy="12" r="3.5"/><path d="m5 19 14-14"/></svg>'
_ICON_FIRST_DOWN = (
    f'{_SVG_OPEN}<path d="M4 12h13"/><path d="m12 7 5 5-5 5"/><path d="M20 6v12"/></svg>'
)
_ICON_NO_FIRST_DOWN = (
    f'{_SVG_OPEN}<path d="M4 12h8"/><path d="m8 8 4 4-4 4"/>'
    '<path d="m15 9 5 6"/><path d="m20 9-5 6"/></svg>'
)
_ICON_FILM = (
    f"{_SVG_OPEN}"
    '<rect x="3" y="5" width="18" height="14" rx="2"/>'
    '<path d="M7 5v14"/><path d="M17 5v14"/>'
    '<path d="M3 9h4"/><path d="M3 15h4"/><path d="M17 9h4"/><path d="M17 15h4"/></svg>'
)
_ICON_BOOK = (
    f"{_SVG_OPEN}"
    '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5z"/>'
    '<path d="M4 20.5A2.5 2.5 0 0 1 6.5 18H20v3H6.5A2.5 2.5 0 0 1 4 20.5z"/>'
    '<path d="M8 7h8"/><path d="M8 10h6"/></svg>'
)
_ICON_EXPAND = (
    f"{_SVG_OPEN}"
    '<path d="M15 3h6v6"/><path d="M9 21H3v-6"/>'
    '<path d="M21 3l-7 7"/><path d="M3 21l7-7"/></svg>'
)
_ICON_CLOSE = f'{_SVG_OPEN}<path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>'


@dataclass(frozen=True, slots=True)
class VerdictStyle:
    """Visual identity for one verdict label."""

    slug: str
    icon: str
    color: str


VERDICT_STYLES: dict[str, VerdictStyle] = {
    "Penalty": VerdictStyle(slug="penalty", icon=_ICON_FLAG, color=_RED),
    "No penalty": VerdictStyle(slug="no-penalty", icon=_ICON_CHECK, color=_GREEN),
    "Touchdown": VerdictStyle(slug="touchdown", icon=_ICON_BALL, color=_GREEN),
    "No touchdown": VerdictStyle(slug="no-touchdown", icon=_ICON_BALL_OFF, color=_RED),
    "Catch": VerdictStyle(slug="catch", icon=_ICON_CATCH, color=_GREEN),
    "Incomplete pass": VerdictStyle(slug="incomplete-pass", icon=_ICON_INCOMPLETE, color=_RED),
    "Fumble": VerdictStyle(slug="fumble", icon=_ICON_FUMBLE, color=_GREEN),
    "No fumble": VerdictStyle(slug="no-fumble", icon=_ICON_NO_FUMBLE, color=_RED),
    "First down": VerdictStyle(slug="first-down", icon=_ICON_FIRST_DOWN, color=_GREEN),
    "No first down": VerdictStyle(slug="no-first-down", icon=_ICON_NO_FIRST_DOWN, color=_RED),
    "Insufficient evidence": VerdictStyle(slug="insufficient", icon=_ICON_HELP, color=_FLAG),
}
_NEUTRAL_STYLE = VerdictStyle(slug="neutral", icon=_ICON_HELP, color=_MUTED)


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


def window_label(
    start_seconds: float,
    end_seconds: float,
    duration_seconds: float,
) -> str:
    """Format the selected action window for display.

    Args:
        start_seconds: Window start in seconds.
        end_seconds: Window end in seconds.
        duration_seconds: Full clip duration in seconds.

    Returns:
        Compact label such as `0.0s – 12.5s · 12.5s of 30s`.
    """
    start = max(0.0, float(start_seconds))
    end = max(start, float(end_seconds))
    duration = max(end, float(duration_seconds))
    return f"{start:.1f}s – {end:.1f}s · {end - start:.1f}s of {duration:g}s"


def window_summary_html(
    start_seconds: float,
    end_seconds: float,
    duration_seconds: float,
) -> str:
    """Render the selected action window as a status line.

    Args:
        start_seconds: Window start in seconds.
        end_seconds: Window end in seconds.
        duration_seconds: Full clip duration in seconds.

    Returns:
        Safe HTML fragment.
    """
    label = html.escape(window_label(start_seconds, end_seconds, duration_seconds), quote=False)
    return f'<p class="rp-window-summary" aria-live="polite">{label}</p>'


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


def review_summary_html(
    *,
    clip_name: str,
    suffix: str,
    size_bytes: int,
    window: str,
    question: str,
) -> str:
    """Render the clip, window, and question summary for review confirmation.

    Args:
        clip_name: Clip filename.
        suffix: Clip extension.
        size_bytes: Clip size in bytes.
        window: Formatted action-window label.
        question: Review question.

    Returns:
        Safe HTML fragment.
    """
    extension = suffix.lstrip(".").upper() or "VIDEO"
    clip_detail = f"{clip_name} · {extension} · {format_file_size(size_bytes)}"
    rows = (
        ("Clip", clip_detail),
        ("Window", window),
        ("Question", question),
    )
    items = "".join(
        '<div class="rp-summary__row">'
        f"<dt>{html.escape(label, quote=False)}</dt>"
        f"<dd>{html.escape(value, quote=False)}</dd>"
        "</div>"
        for label, value in rows
    )
    return f'<dl class="rp-summary">{items}</dl>'


_REPORT_CSS = """
:root {
  --canvas: #F7F5EF;
  --surface: #FFFFFF;
  --border: #DDD8CC;
  --ink: #161616;
  --muted: #6E6A60;
  --amber: #D9A521;
  --red: #C5453B;
  --green: #2F7D4F;
  --sans: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--canvas);
  color: var(--ink);
  font-family: var(--sans);
  line-height: 1.55;
}
.report { max-width: 860px; margin: 0 auto; padding: 36px 24px 56px; }
.rp-topbar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
}
.rp-brand {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  font-size: 15px;
  font-weight: 650;
}
.rp-brand__mark img { display: block; width: 24px; height: 24px; }
.rp-brand__meta { color: var(--muted); font-size: 12px; }
.rp-verdict {
  --rp-verdict-accent: #6E6A60;
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 18px;
  margin: 22px 0 28px;
  padding: 20px 22px;
  border: 1px solid var(--border);
  border-left: 4px solid var(--rp-verdict-accent);
  border-radius: 8px;
  background: var(--surface);
}
.rp-verdict--penalty { --rp-verdict-accent: #C5453B; }
.rp-verdict--no-penalty { --rp-verdict-accent: #2F7D4F; }
.rp-verdict--touchdown { --rp-verdict-accent: #2F7D4F; }
.rp-verdict--no-touchdown { --rp-verdict-accent: #C5453B; }
.rp-verdict--catch { --rp-verdict-accent: #2F7D4F; }
.rp-verdict--incomplete-pass { --rp-verdict-accent: #C5453B; }
.rp-verdict--fumble { --rp-verdict-accent: #2F7D4F; }
.rp-verdict--no-fumble { --rp-verdict-accent: #C5453B; }
.rp-verdict--first-down { --rp-verdict-accent: #2F7D4F; }
.rp-verdict--no-first-down { --rp-verdict-accent: #C5453B; }
.rp-verdict--insufficient { --rp-verdict-accent: #D9A521; }
.rp-verdict__icon {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 44px;
  height: 44px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--canvas);
}
.rp-verdict__icon img { display: block; width: 24px; height: 24px; }
.rp-verdict__eyebrow {
  margin: 0 0 2px;
  color: var(--muted);
  font: 500 10px var(--mono);
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.rp-verdict__label {
  margin: 0 0 4px;
  font-size: 32px;
  font-weight: 650;
  line-height: 1.1;
  letter-spacing: -0.02em;
}
.rp-verdict__question,
.rp-verdict__context { color: var(--muted); font-size: 13px; line-height: 1.45; }
.rp-verdict__context { margin-top: 2px; font-family: var(--mono); font-size: 11px; }
.section-title {
  margin: 26px 0 10px;
  padding-bottom: 7px;
  border-bottom: 1px solid var(--border);
  font-size: 16px;
  font-weight: 600;
  letter-spacing: -0.01em;
}
.rp-rule-panel {
  padding: 18px 20px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
.rp-reason p { margin: 0 0 10px; font-size: 14px; line-height: 1.7; }
.rp-reason p:last-child { margin-bottom: 0; }
.rp-citation {
  display: inline;
  padding: 1px 5px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--canvas);
  color: var(--ink);
  font: 500 0.84em var(--mono);
  white-space: nowrap;
}
.rp-sources {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 14px;
  padding-top: 11px;
  border-top: 1px solid var(--border);
}
.rp-sources__label { color: var(--muted); font-size: 11px; font-weight: 600; }
.rp-sources__chips { display: flex; flex-wrap: wrap; gap: 6px; }
.meta-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 12px; font-size: 12px; }
.meta-chip {
  padding: 2px 6px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--muted);
  font: 11px var(--mono);
}
.frames { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px; }
.frame {
  position: relative;
  margin: 0;
  overflow: hidden;
  aspect-ratio: 16 / 9;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--canvas);
  break-inside: avoid;
}
.frame img { display: block; width: 100%; height: 100%; object-fit: cover; }
.frame figcaption {
  position: absolute;
  left: 7px;
  bottom: 7px;
  padding: 2px 5px;
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 6px;
  background: rgba(22, 22, 22, 0.82);
  color: #fff;
  font: 600 11px var(--mono);
}
.empty { color: var(--muted); font-size: 13px; }
.footer { margin-top: 32px; color: var(--muted); font-size: 11px; }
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
        f"<title>rule-proof NFL review: {escaped_clip}</title>"
        f"<style>{_REPORT_CSS}</style></head>"
        '<body><main class="report">'
        f"{brand_html(meta='NFL rulebook review')}"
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


def citations_html(citations: Sequence[str], *, label: str = "Cited pages") -> str:
    """Render a summary row of cited rulebook pages.

    Args:
        citations: Citation labels without surrounding brackets.
        label: Short label shown before the chips.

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
        f'<span class="rp-sources__label">{html.escape(label, quote=False)}</span>'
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


def brand_html(*, meta: str = "") -> str:
    """Return the static top brand bar markup used in reports.

    Args:
        meta: Optional short context label shown beside the brand.

    Returns:
        Safe HTML fragment.
    """
    meta_html = (
        f'<span class="rp-brand__meta">{html.escape(meta, quote=False)}</span>' if meta else ""
    )
    mark = _svg_img(_ICON_MARK, _INK)
    return (
        '<header class="rp-topbar">'
        f'<div class="rp-brand"><span class="rp-brand__mark">{mark}</span>'
        "<span>rule-proof</span></div>"
        f"{meta_html}</header>"
    )


def landing_intro_html() -> str:
    """Return the landing-page hero copy.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<section class="rp-hero">'
        '<h1 class="rp-hero__title">Check the call against the '
        '<span class="rp-mark">rulebook</span>.</h1>'
        '<p class="rp-hero__sub">Evaluate your clips for penalties, catches, '
        "fumbles, touchdowns, or first downs against cited rulebook pages, or chat "
        "with the rule expert agent about any NFL rule.</p>"
        '<p class="rp-hero__privacy">Retrieval stays on your machine. Only sampled '
        "frames and your question go to OpenRouter.</p>"
        "</section>"
    )


def landing_facts_html() -> str:
    """Return the compact capabilities strip for the landing page.

    Returns:
        Safe HTML fragment.
    """
    facts = (
        ("Local retrieval", "Rulebook chunks in LanceDB"),
        ("Cited verdicts", "Rulebook pages in reasoning"),
        ("Clip window", "Up to 15 seconds"),
        ("Formats", "MP4, MOV, or WebM"),
    )
    items = "".join(
        f"<li><strong>{html.escape(title, quote=False)}</strong>"
        f"<span>{html.escape(detail, quote=False)}</span></li>"
        for title, detail in facts
    )
    return f'<ul class="rp-facts" aria-label="App capabilities">{items}</ul>'


def mode_card_html(
    *,
    kind: Literal["clip", "rule_expert"],
    title: str,
    description: str,
    tags: Sequence[str] = (),
) -> str:
    """Render one mode card's icon, title, description, capability tags, and example.

    Args:
        kind: Mode card variant.
        title: Short mode name.
        description: One-sentence explanation.
        tags: Short capability labels.

    Returns:
        Safe HTML fragment.
    """
    icon = _svg_img(
        _ICON_FILM if kind == "clip" else _ICON_BOOK,
        _GREEN if kind == "clip" else _INK,
    )
    variant = "rp-mode-card--primary" if kind == "clip" else "rp-mode-card--secondary"
    tags_html = (
        '<div class="rp-mode-card__tags">'
        + "".join(f"<span>{html.escape(tag, quote=False)}</span>" for tag in tags)
        + "</div>"
        if tags
        else ""
    )
    if kind == "clip":
        example_html = (
            '<div class="rp-mode-card__example">'
            '<span class="rp-mode-card__example-label">Example review</span>'
            '<p class="rp-example__question"><strong>Question</strong> '
            "Was it a catch?</p>"
            '<div class="rp-example__head">'
            '<span class="rp-example__badge rp-example__badge--catch">Catch</span>'
            '<span class="rp-example__meta">1.2s clip window</span>'
            "</div>"
            "<p><strong>Reasoning</strong> Control and a football move "
            '<span class="rp-example__cite">[2026 NFL Rulebook p. 31]</span>.</p>'
            "</div>"
        )
    else:
        example_html = (
            '<div class="rp-mode-card__example">'
            '<span class="rp-mode-card__example-label">Example chat</span>'
            '<p class="rp-example__question"><strong>You</strong> '
            "What makes a catch complete?</p>"
            "<p><strong>Rule Expert</strong> Control, a football move, and keeping "
            "the ball secure through the ground "
            '<span class="rp-example__cite">'
            "[2026 NFL Rulebook p. 31]</span>.</p>"
            "</div>"
        )
    return (
        f'<article class="rp-mode-card {variant}">'
        f'<div class="rp-mode-card__icon">{icon}</div>'
        f'<h2 class="rp-mode-card__title">{html.escape(title, quote=False)}</h2>'
        f'<p class="rp-mode-card__desc">{html.escape(description, quote=False)}</p>'
        f"{tags_html}"
        f"{example_html}"
        "</article>"
    )


def footer_html(version: str) -> str:
    """Render the app footer with version and source details.

    Args:
        version: Application version string.

    Returns:
        Safe HTML fragment.
    """
    escaped_version = html.escape(version, quote=False)
    return (
        '<footer class="rp-footer">'
        f'<span class="rp-footer__version">v{escaped_version}</span>'
        '<p class="rp-footer__note">Retrieval stays local. '
        "Not affiliated with the NFL.</p>"
        '<a class="rp-footer__link" href="https://github.com/Noahh01/rule-proof" '
        'target="_blank" rel="noopener noreferrer">Source on GitHub</a>'
        "</footer>"
    )


def stepper_html(active_step: int, *, complete: bool = False) -> str:
    """Render the persistent clip-review step indicator.

    Args:
        active_step: Current step number from 1 to 3.
        complete: Whether the review step is complete.

    Returns:
        Safe HTML fragment.
    """
    steps = ((1, "Clip"), (2, "Question"), (3, "Review"))
    items: list[str] = []
    for number, label in steps:
        state = "done" if complete or number < active_step else ""
        if not complete and number == active_step:
            state = "active"
        current = ' aria-current="step"' if state == "active" else ""
        items.append(
            f'<li class="rp-stepper__item rp-stepper__item--{state or "todo"}"{current}>'
            f'<span class="rp-stepper__num">{number}</span>'
            f'<span class="rp-stepper__label">{label}</span>'
            "</li>"
        )
    return (
        '<nav class="rp-stepper" aria-label="Clip review steps">'
        f'<ol class="rp-stepper__list">{"".join(items)}</ol></nav>'
    )


def step_header_html(title: str, description: str) -> str:
    """Render a step header for the review flow.

    Args:
        title: Short step title.
        description: One-line explanation of the step.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<div class="rp-step">'
        "<div>"
        f'<h2 class="rp-step__title">{html.escape(title, quote=False)}</h2>'
        f'<p class="rp-step__desc">{html.escape(description, quote=False)}</p>'
        "</div></div>"
    )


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


def verdict_html(
    verdict: str,
    question: str,
    *,
    clip_name: str = "",
    window: str = "",
) -> str:
    """Render the ruling strip with verdict style and review context.

    Args:
        verdict: Verdict label returned by the workflow.
        question: Question that was reviewed.
        clip_name: Optional reviewed clip filename.
        window: Optional formatted action-window label.

    Returns:
        Safe HTML fragment.
    """
    style = verdict_style(verdict)
    label = html.escape(verdict, quote=False)
    question_text = html.escape(question, quote=False)
    icon = _svg_img(style.icon, style.color)
    context_parts = [part for part in (clip_name, window) if part]
    context_text = html.escape(" · ".join(context_parts), quote=False)
    context_html = f'<div class="rp-verdict__context">{context_text}</div>' if context_parts else ""
    return (
        f'<section class="rp-verdict rp-verdict--{style.slug}" aria-label="Ruling">'
        f'<div class="rp-verdict__icon">{icon}</div>'
        "<div>"
        '<p class="rp-verdict__eyebrow">Ruling</p>'
        f'<div class="rp-verdict__label">{label}</div>'
        f'<div class="rp-verdict__question">Question: {question_text}</div>'
        f"{context_html}"
        "</div></section>"
    )


def carousel_html(frames: Sequence[ClipEvidenceFrame]) -> str:
    """Render sampled evidence frames as a horizontal filmstrip.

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
    expand_icon = _svg_img(_ICON_EXPAND, _INK)
    close_icon = _svg_img(_ICON_CLOSE, _INK)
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


def loading_html(*, clip_name: str = "", question: str = "", window: str = "") -> str:
    """Render the review-in-progress status panel.

    Args:
        clip_name: Optional clip filename shown as review context.
        question: Optional review question shown as review context.
        window: Optional formatted action-window label.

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
    if window:
        context_parts.append(
            '<span class="rp-loading__ctx">'
            '<span class="rp-loading__ctx-label">Window</span>'
            f'<span class="rp-loading__chip">{html.escape(window, quote=False)}</span>'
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
    stages = (
        "Sampling frames",
        "Observing clip",
        "Retrieving rules",
        "Deciding verdict",
    )
    stage_items = "".join(
        f'<li class="rp-stage" style="--stage-index: {index - 1}">'
        '<span class="rp-loading__stage-num">'
        f"{index:02d}</span>{html.escape(stage, quote=False)}</li>"
        for index, stage in enumerate(stages, start=1)
    )
    return (
        '<section class="rp-loading" role="status" aria-live="polite">'
        '<div class="rp-loading__status">'
        '<span class="rp-loading__dot" aria-hidden="true"></span>'
        "Review in progress"
        "</div>"
        '<div class="rp-loading__head">'
        '<h2 class="rp-loading__title">Reviewing the clip</h2>'
        '<span class="rp-loading__elapsed" aria-hidden="true">0s elapsed</span>'
        "</div>"
        '<p class="rp-loading__lead">Sampling frames, observing the clip, retrieving '
        "rulebook rules, and deciding a verdict. This can take a minute.</p>"
        f"{context}"
        f'<ol class="rp-loading__stages" aria-label="Review stages">{stage_items}</ol>'
        '<p class="rp-loading__hint">Leave this tab open. The result appears here '
        "when the review finishes.</p>"
        "</section>"
        "<script>"
        "(function () {"
        'const loading = document.querySelector(".rp-loading");'
        'const behavior = window.matchMedia("(prefers-reduced-motion: reduce)").matches'
        ' ? "auto" : "smooth";'
        "requestAnimationFrame(() => loading?.scrollIntoView({ behavior, "
        'block: "center" }));'
        'const elapsed = document.querySelector(".rp-loading__elapsed");'
        "const started = Date.now();"
        "const timer = setInterval(() => {"
        "if (!elapsed || !document.body.contains(elapsed)) {"
        "clearInterval(timer);"
        "return;"
        "}"
        "const seconds = (Date.now() - started) / 1000;"
        'elapsed.textContent = Math.floor(seconds) + "s elapsed";'
        "}, 500);"
        "})();"
        "</script>"
    )


def chat_empty_html() -> str:
    """Render the empty rule-expert transcript state.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<section class="rp-chat-empty">'
        "<h1>Ask the rulebook</h1>"
        "<p>Ask about a definition, penalty, or exception and get cited answers.</p>"
        "</section>"
    )


def chat_role_label_html(role: Literal["user", "assistant"], timestamp: str = "") -> str:
    """Render a minimal transcript role label with an optional timestamp.

    Args:
        role: Message author role.
        timestamp: Optional formatted message time.

    Returns:
        Safe HTML fragment.
    """
    label = "You" if role == "user" else "Rule Expert"
    time_html = (
        f'<span class="rp-chat-role__time">{html.escape(timestamp, quote=False)}</span>'
        if timestamp
        else ""
    )
    return f'<span class="rp-chat-role rp-chat-role--{role}"><span>{label}</span>{time_html}</span>'


def user_message_html(content: str) -> str:
    """Render a user chat message as a safe neutral card.

    Args:
        content: Raw user message text.

    Returns:
        Safe HTML fragment.
    """
    escaped = html.escape(content, quote=False).replace("\n", "<br>")
    return f'<div class="rp-chat-user">{escaped}</div>'


def answer_markdown(content: str) -> str:
    """Prepare assistant Markdown with styled inline citation chips.

    Args:
        content: Assistant answer text in Markdown.

    Returns:
        Markdown string safe for `st.markdown(..., unsafe_allow_html=True)`.
    """
    text = content.strip() or "No answer was returned."
    parts: list[str] = []
    last = 0
    for match in _CITATION_PATTERN.finditer(text):
        parts.append(html.escape(text[last : match.start()], quote=False))
        citation = html.escape(match.group(0), quote=False)
        parts.append(f'<span class="rp-citation">{citation}</span>')
        last = match.end()
    parts.append(html.escape(text[last:], quote=False))
    return "".join(parts)


def chat_sources_html(content: str) -> str:
    """Render source chips for an assistant answer.

    Args:
        content: Assistant answer text.

    Returns:
        Safe HTML fragment, or an empty string when no pages are cited.
    """
    return citations_html(extract_citations(content), label="Sources")


def chat_status_html() -> str:
    """Render the assistant sending status line.

    Returns:
        Safe HTML fragment.
    """
    return (
        '<div class="rp-chat-status" role="status" aria-live="polite">'
        '<span class="rp-chat-status__dot" aria-hidden="true"></span>'
        "Searching the rulebook…</div>"
    )


def chat_scroll_html(token: str = "") -> str:
    """Return a script that scrolls the transcript to its newest message.

    Args:
        token: Changing marker so repeated renders re-execute the script.

    Returns:
        HTML script fragment.
    """
    marker = html.escape(token, quote=False)
    return (
        "<script>"
        f"/* chat-scroll:{marker} */"
        "(function () {"
        'const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;'
        'const el = document.querySelector(".st-key-chat-transcript");'
        "if (!el) return;"
        "const scroll = () => {"
        'el.scrollTo({ top: el.scrollHeight, behavior: reduce ? "auto" : "smooth" });'
        "};"
        "scroll();"
        "requestAnimationFrame(scroll);"
        "const observer = new MutationObserver(scroll);"
        "observer.observe(el, { childList: true, subtree: true, characterData: true });"
        "setTimeout(() => observer.disconnect(), 3000);"
        "[80, 160, 320, 640].forEach((delay) => setTimeout(scroll, delay));"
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
        'const target = document.querySelector(".st-key-app-bar")'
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
        f'<div class="rp-callout rp-callout--error" role="alert"><strong>{heading}</strong>'
        f"<p>{body}</p></div>"
    )
