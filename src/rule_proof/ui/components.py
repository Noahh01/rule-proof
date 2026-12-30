import html
from collections.abc import Sequence
from typing import Literal

from rule_proof.agents.models import ClipEvidenceFrame
from rule_proof.citations import extract_citations
from rule_proof.ui.formatting import format_file_size, format_timestamp, window_label
from rule_proof.ui.report import _wrap_citations, citations_html
from rule_proof.ui.theme import (
    _GREEN,
    _ICON_BOOK,
    _ICON_CLOSE,
    _ICON_EXPAND,
    _ICON_FILM,
    _INK,
    _svg_img,
)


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
    return _wrap_citations(text)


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
