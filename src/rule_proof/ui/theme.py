import base64
from dataclasses import dataclass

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

PAGE_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<rect width="24" height="24" rx="5" fill="#D9A521"/>'
    '<g fill="none" stroke="#161616" stroke-width="1.75" stroke-linecap="round" '
    'stroke-linejoin="round">'
    '<path d="M5 4h11a2 2 0 0 1 2 2v14H7a2 2 0 0 1-2-2z"/>'
    '<path d="M5 17a2 2 0 0 1 2-2h11"/>'
    '<path d="m9 8 2 2 4-4"/>'
    "</g></svg>"
)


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
