"""Reusable interface pieces for the ThreatTrace dashboard.

All dynamic text passes through :func:`esc` before it reaches the page, so
values coming from uploaded CSV files or model output cannot inject markup.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable, Sequence

import streamlit as st


THEME_DIR = Path(__file__).resolve().parent
FAVICON_PATH = THEME_DIR / "favicon.png"

NAV_KEY = "dashboard_navigation"


# =====================================================================
# Small utilities
# =====================================================================

def esc(value) -> str:
    """HTML-escape any value for safe use in markup."""

    return html.escape("" if value is None else str(value), quote=True)


def markup(fragment: str) -> None:
    """Render trusted HTML.

    Streamlit parses Markdown first, where indented lines become code blocks
    and blank lines end an HTML block. Flattening the fragment avoids both.
    """

    flat = " ".join(
        line.strip() for line in fragment.strip().splitlines() if line.strip()
    )
    st.markdown(flat, unsafe_allow_html=True)


def _streamlit_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except (AttributeError, ValueError):
        return (0, 0)


def stretch() -> dict:
    """Full-width keyword for widgets, across Streamlit versions."""

    if _streamlit_version() >= (1, 50):
        return {"width": "stretch"}

    return {"use_container_width": True}


def prediction_column_config() -> dict:
    """Column configuration that draws probabilities as progress bars."""

    config = {}

    for name in ("Attack Probability", "Classification Confidence"):
        config[name] = st.column_config.ProgressColumn(
            name,
            min_value=0.0,
            max_value=1.0,
            format="%.3f",
        )

    return config


def percent(value, digits: int = 2) -> str:
    """Format a 0-1 probability (or an already scaled percentage)."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if 0 <= number <= 1:
        number *= 100

    return f"{number:.{digits}f}%"


# =====================================================================
# Theme
# =====================================================================

def _stylesheet() -> str:
    return (THEME_DIR / "styles.css").read_text(encoding="utf-8")


def inject_theme() -> None:
    """Inject the ThreatTrace stylesheet. Call once per script run."""

    st.markdown(
        f"<style>{_stylesheet()}</style>",
        unsafe_allow_html=True,
    )


# =====================================================================
# Navigation and shell
# =====================================================================

_LOGO = (
    '<svg width="38" height="38" viewBox="0 0 36 36" aria-hidden="true" focusable="false">'
    '<rect x="1" y="1" width="34" height="34" fill="#5B2EF2" stroke="#16133F" stroke-width="2"/>'
    '<path d="M6 25H14V12H22V20H29" fill="none" stroke="#C6F23C" stroke-width="3" '
    'stroke-linecap="square" stroke-linejoin="miter"/>'
    '<circle cx="29" cy="20" r="3.2" fill="#FF5C47" stroke="#16133F" stroke-width="1.5"/>'
    "</svg>"
)


def brand() -> str:
    return (
        '<div class="tt-brand" role="img" aria-label="ThreatTrace 129">'
        f"{_LOGO}"
        '<span class="wm">ThreatTrace<span class="tag">129</span></span>'
        "</div>"
    )


def render_brand_only() -> None:
    """Minimal header used when the app cannot continue (e.g. models missing)."""

    with st.container(key="topbar"):
        markup(brand())


def render_topbar(models: dict, pages: Sequence[str]) -> str:
    """Draw the sticky navigation bar and return the selected page."""

    with st.container(key="topbar"):
        left, middle, right = st.columns([1.2, 2.7, 1.2])

        with left:
            markup(brand())

        with middle:
            page = st.radio(
                "Dashboard Navigation",
                list(pages),
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key=NAV_KEY,
            )

        with right:
            ready = bool(models) and "binary" in models and "multiclass" in models
            state = "loaded" if ready else "unavailable"
            markup(
                f'<div class="tt-status" role="status" aria-label="Binary and multiclass models {state}">'
                f'<span class="tt-chip" title="Binary model {state}"><i class="dot"></i>Binary</span>'
                f'<span class="tt-chip" title="Multiclass model {state}"><i class="dot"></i>Multiclass</span>'
                "</div>"
            )

    return page


def _goto(page: str) -> None:
    st.session_state[NAV_KEY] = page


def go_button(label: str, target: str, key: str, primary: bool = False) -> None:
    """A button that switches the dashboard to another page."""

    st.button(
        label,
        key=key,
        type="primary" if primary else "secondary",
        on_click=_goto,
        args=(target,),
    )


# =====================================================================
# Page furniture
# =====================================================================

def page_header(index: str, kicker: str, title_html: str, lede: str) -> None:
    """Editorial page header. ``title_html`` is trusted markup."""

    markup(
        f"""
        <header class="tt-ph">
        <span class="ghost" aria-hidden="true">{esc(index)}</span>
        <div class="meta"><span class="idx">{esc(index)}</span><span class="bar"></span><span>{esc(kicker)}</span></div>
        <h1>{title_html}</h1>
        <p class="lede">{esc(lede)}</p>
        </header>
        """
    )


def section_head(number: str, title: str, note: str | None = None) -> None:
    note_html = f'<span class="note">{esc(note)}</span>' if note else ""

    markup(
        f"""
        <div class="tt-sec">
        <span class="n">{esc(number)}</span>
        <h2>{esc(title)}</h2>
        <span class="rule"></span>
        {note_html}
        </div>
        """
    )


def subheading(text: str) -> None:
    markup(f'<div class="tt-sub">{esc(text)}</div>')


def tile(
    label: str,
    value,
    tone: str = "",
    sub: str | None = None,
    size: str = "",
    unit: str | None = None,
    corner: str | None = None,
) -> str:
    """Return the HTML of one metric tile.

    tone: coral | lime | lav | cyan | violet | cobalt | ink | "" (paper)
    size: xl | sm | ""
    """

    unit_html = f'<span class="u">{esc(unit)}</span>' if unit else ""
    sub_html = f'<div class="sub">{esc(sub)}</div>' if sub else ""
    corner_html = f"<span>{esc(corner)}</span>" if corner else ""
    val_cls = "val sm" if size == "sm" else "val"
    tile_cls = f"tt-tile {tone} {'xl' if size == 'xl' else ''}".strip()

    return (
        f'<div class="{tile_cls}">'
        f'<div class="lbl"><span>{esc(label)}</span>{corner_html}</div>'
        f'<div class="{val_cls}">{esc(value)}{unit_html}</div>'
        f"{sub_html}"
        "</div>"
    )


def composition_bar(parts: Iterable[tuple[str, float, str]]) -> str:
    """Return HTML for a segmented ratio bar.

    parts: (label, count, tone) where tone is coral | lime | cyan | violet.
    """

    parts = [(label, float(count), tone) for label, count, tone in parts]
    total = sum(count for _, count, _ in parts) or 1.0

    colors = {
        "coral": "var(--coral)",
        "lime": "var(--lime)",
        "cyan": "var(--cyan)",
        "violet": "var(--violet)",
    }

    segments = "".join(
        f'<div class="seg {tone}" style="width:{count / total * 100:.3f}%"></div>'
        for _, count, tone in parts
        if count > 0
    )

    keys = "".join(
        f'<span style="--k:{colors.get(tone, "var(--lime)")}">'
        f"{esc(label)} {count / total * 100:.1f}%</span>"
        for label, count, tone in parts
    )

    summary = ", ".join(
        f"{label} {count / total * 100:.1f} percent"
        for label, count, _ in parts
    )

    return (
        '<div class="tt-comp">'
        f'<div class="track" role="img" aria-label="{esc(summary)}">{segments}</div>'
        f'<div class="key">{keys}</div>'
        "</div>"
    )


def empty_state(message: str, symbol: str = "!") -> None:
    markup(
        f"""
        <div class="tt-empty" role="status">
        <span class="sym" aria-hidden="true">{esc(symbol)}</span>
        <p>{esc(message)}</p>
        </div>
        """
    )


def pipeline(steps: Sequence[tuple[str, str, str, str]]) -> None:
    """Four-step progress strip.

    steps: (number, title, description, state) with state done | active | todo.
    """

    cells = []

    for number, title, desc, state in steps:
        current = ' aria-current="step"' if state == "active" else ""

        cells.append(
            f'<div class="st {esc(state)}"{current}>'
            f'<div class="n">{esc(number)}</div>'
            f'<div class="t">{esc(title)}</div>'
            f'<div class="d">{esc(desc)}</div>'
            "</div>"
        )

    markup(
        '<div class="tt-pipe" role="group" aria-label="Analysis progress">'
        + "".join(cells)
        + "</div>"
    )


# =====================================================================
# Footer
# =====================================================================

def render_footer(models: dict | None = None) -> None:
    accuracy = None
    classes = None
    features = None

    if models:
        try:
            accuracy = models["binary"]["metadata"].get("test_accuracy")
            classes = models["multiclass"]["metadata"].get("number_of_classes")
            features = len(models["binary"]["features"])
        except (KeyError, TypeError, AttributeError):
            pass

    model_items = []

    if accuracy is not None:
        model_items.append(f"Binary accuracy {accuracy * 100:.2f}%")
    if classes is not None:
        model_items.append(f"{esc(classes)} traffic classes")
    if features is not None:
        model_items.append(f"{esc(features)} flow features")

    if not model_items:
        model_items.append("Models not loaded")

    model_html = "".join(f"<li>{item}</li>" for item in model_items)

    markup(
        f"""
        <footer class="tt-footer">
        <div class="top">
        <p class="lead">Autonomous network intrusion forensics &amp; <b>real-time threat classification.</b></p>
        <div><div class="hd">System</div><ul><li>Network Intrusion Detection</li><li>Binary + multiclass analysis</li><li>CSV flow upload</li></ul></div>
        <div><div class="hd">Engine</div><ul><li>XGBoost</li><li>Explainable AI with SHAP</li><li>Streamlit dashboard</li></ul></div>
        <div><div class="hd">Models</div><ul>{model_html}</ul></div>
        </div>
        <div class="word" aria-hidden="true">Threat<span>Trace</span></div>
        <div class="base"><span>ThreatTrace-129</span><span>Academic project</span></div>
        </footer>
        """
    )
