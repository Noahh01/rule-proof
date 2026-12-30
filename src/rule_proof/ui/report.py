import html
from collections.abc import Sequence

from rule_proof.agents.models import ClipEvidenceFrame
from rule_proof.citations import CITATION_PATTERN, extract_citations
from rule_proof.ui.formatting import format_timestamp
from rule_proof.ui.theme import _ICON_MARK, _INK, _svg_img, verdict_style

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


def _wrap_citations(text: str) -> str:
    parts: list[str] = []
    last = 0
    for match in CITATION_PATTERN.finditer(text):
        parts.append(html.escape(text[last : match.start()], quote=False))
        citation = html.escape(match.group(0), quote=False)
        parts.append(f'<span class="rp-citation">{citation}</span>')
        last = match.end()
    parts.append(html.escape(text[last:], quote=False))
    return "".join(parts)


def _render_inline_citations(text: str) -> str:
    return _wrap_citations(text).replace("\n", "<br>")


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
