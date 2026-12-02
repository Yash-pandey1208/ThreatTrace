"""Design tokens shared by the CSS, the HTML helpers and the Plotly charts."""

from __future__ import annotations

PAPER = "#ECE7DB"
PAPER_HI = "#F7F3EA"
INK = "#16133F"
INK_2 = "#4B4778"
VIOLET = "#5B2EF2"
COBALT = "#2547FF"
CYAN = "#17D0E6"
CORAL = "#FF5C47"
LIME = "#C6F23C"
LAVENDER = "#DCD3FF"

FONT_BODY = "Instrument Sans, Inter, Segoe UI, system-ui, sans-serif"
FONT_DISPLAY = "Bricolage Grotesque, Inter Display, Segoe UI, system-ui, sans-serif"
FONT_MONO = "JetBrains Mono, Cascadia Mono, Consolas, monospace"

COLORWAY = [VIOLET, CORAL, CYAN, COBALT, LIME, LAVENDER]


def style_figure(fig, height: int = 380, title: str | None = None):
    """Apply the ThreatTrace look to a Plotly figure and return it.

    Only presentation is changed here. Data, traces and hover content are
    left exactly as the caller built them.
    """

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=COLORWAY,
        font=dict(family=FONT_BODY, color=INK, size=13),
        margin=dict(l=12, r=18, t=62 if (title or fig.layout.title.text) else 24, b=16),
        hoverlabel=dict(
            bgcolor=INK,
            bordercolor=INK,
            font=dict(family=FONT_MONO, color=PAPER, size=12),
        ),
        legend=dict(
            font=dict(family=FONT_MONO, size=11, color=INK),
            bgcolor="rgba(0,0,0,0)",
        ),
    )

    text = title if title is not None else fig.layout.title.text
    if text:
        fig.update_layout(
            title=dict(
                text=text,
                x=0.01,
                xanchor="left",
                font=dict(family=FONT_DISPLAY, size=20, color=INK),
            )
        )

    axis = dict(
        showline=True,
        linecolor=INK,
        linewidth=2,
        gridcolor="rgba(22,19,63,0.12)",
        zeroline=False,
        ticks="outside",
        tickcolor=INK,
        tickfont=dict(family=FONT_MONO, size=11, color=INK),
        title=dict(font=dict(family=FONT_MONO, size=11, color=INK_2)),
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)

    return fig
