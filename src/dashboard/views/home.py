import streamlit as st
import pandas as pd
import plotly.express as px

from src.dashboard.theme import tokens, ui


FEATURES = [
    (
        "01",
        "Traffic Analysis",
        "Upload network traffic CSV files.",
    ),
    (
        "02",
        "Threat Detection",
        "Identify benign and malicious traffic.",
    ),
    (
        "03",
        "Attack Classification",
        "Predict the type of detected attack.",
    ),
    (
        "04",
        "Explainable AI",
        "Understand why the model made a prediction.",
    ),
]


def _render_empty_overview(models):
    """Overview shown before any traffic has been analyzed."""

    ui.empty_state(
        "No traffic analysis is available yet. "
        "Go to the Analyze Traffic page and upload a compatible CSV file.",
        symbol="?",
    )

    ui.go_button(
        "Go to Analyze Traffic",
        "Analyze Traffic",
        key="overview_go_analyze",
        primary=True,
    )

    models_ready = bool(models) and "binary" in models and "multiclass" in models
    model_state = "Loaded" if models_ready else "Unavailable"

    ui.section_head("A", "System Status")

    ui.markup(
        f"""
        <div class="tt-grid" style="--cols: repeat(3, minmax(0, 1fr))">
        {ui.tile("Dashboard", "Ready", tone="lime", size="sm")}
        {ui.tile("Binary Model", model_state, tone="violet", size="sm")}
        {ui.tile("Multiclass Model", model_state, tone="cyan", size="sm")}
        </div>
        """
    )

    ui.section_head("B", "Available Features")

    items = "".join(
        f'<li><span class="k">{ui.esc(number)}</span>'
        f'<span class="h">{ui.esc(title)}</span>'
        f'<p class="p">{ui.esc(text)}</p></li>'
        for number, title, text in FEATURES
    )

    ui.markup(f'<ul class="tt-list">{items}</ul>')


def _traffic_donut(benign_flows, suspicious_flows):
    traffic_data = pd.DataFrame({
        "Traffic Type": ["Benign", "Suspicious"],
        "Count": [benign_flows, suspicious_flows]
    })

    fig_pie = px.pie(
        traffic_data,
        names="Traffic Type",
        values="Count",
        title="Benign vs Suspicious Traffic",
        hole=0.58,
        color="Traffic Type",
        color_discrete_map={
            "Benign": tokens.LIME,
            "Suspicious": tokens.CORAL,
        },
    )

    fig_pie.update_traces(
        marker=dict(line=dict(color=tokens.INK, width=2.5)),
        textinfo="percent",
        textfont=dict(family=tokens.FONT_MONO, size=13, color=tokens.INK),
        sort=False,
    )

    total = benign_flows + suspicious_flows

    fig_pie.add_annotation(
        text=f"<b>{total:,}</b><br>flows",
        showarrow=False,
        font=dict(family=tokens.FONT_DISPLAY, size=22, color=tokens.INK),
    )

    fig_pie.update_layout(
        legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
    )

    return tokens.style_figure(fig_pie, height=400)


def _class_bars(result):
    attack_data = (
        result["Attack Type"]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .reset_index()
    )

    attack_data.columns = ["Attack Type", "Count"]

    attack_data["Kind"] = [
        "Benign" if label.strip().lower() == "benign" else "Suspicious"
        for label in attack_data["Attack Type"]
    ]

    # Largest class at the top of the horizontal chart.
    attack_data = attack_data.sort_values("Count", ascending=True)

    fig_bar = px.bar(
        attack_data,
        x="Count",
        y="Attack Type",
        orientation="h",
        title="Traffic by Predicted Class",
        color="Kind",
        color_discrete_map={
            "Benign": tokens.LIME,
            "Suspicious": tokens.VIOLET,
        },
        text="Count",
    )

    fig_bar.update_traces(
        marker=dict(line=dict(color=tokens.INK, width=2)),
        textposition="outside",
        cliponaxis=False,
        textfont=dict(family=tokens.FONT_MONO, size=11, color=tokens.INK),
    )

    fig_bar.update_layout(
        showlegend=True,
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom", title_text=""),
        yaxis_title=None,
        bargap=0.28,
    )

    height = max(380, 40 * len(attack_data) + 150)

    return tokens.style_figure(fig_bar, height=height)


def render_home(models=None, result=None):
    """
    Display the ThreatTrace dashboard overview.

    Parameters:
        models: Loaded model information (optional).
        result: DataFrame containing analyzed network traffic (optional).
    """

    ui.page_header(
        "02",
        "Overview",
        "Network security <em>overview</em>",
        "Monitor network traffic, identify suspicious activity, "
        "and understand potential cyber threats.",
    )

    # -------------------------------------------------
    # CASE 1: No traffic analysis has been performed
    # -------------------------------------------------
    if result is None or result.empty:
        _render_empty_overview(models)
        return

    # -------------------------------------------------
    # CASE 2: Display analysis results
    # -------------------------------------------------

    required_columns = ["Threat Status", "Attack Type"]

    missing_columns = [
        column for column in required_columns
        if column not in result.columns
    ]

    if missing_columns:
        st.error(
            "Analysis results are missing required columns: "
            + ", ".join(missing_columns)
        )
        return

    total_flows = len(result)

    suspicious_flows = int((
        result["Threat Status"].astype(str).str.lower() != "benign"
    ).sum())

    benign_flows = total_flows - suspicious_flows

    attack_rate = (
        suspicious_flows / total_flows * 100
        if total_flows > 0 else 0
    )

    # KPI band
    ui.section_head("A", "Traffic Analysis Summary")

    ui.markup(
        f"""
        <div class="tt-band">
        <div class="c"><span class="lbl">Total Flows</span><span class="val">{total_flows:,}</span></div>
        <div class="c warn"><span class="lbl">Suspicious Flows</span><span class="val">{suspicious_flows:,}</span></div>
        <div class="c ok"><span class="lbl">Benign Flows</span><span class="val">{benign_flows:,}</span></div>
        <div class="c hot"><span class="lbl">Threat Rate</span><span class="val">{attack_rate:.2f}<span style="font-size:.5em">%</span></span></div>
        </div>
        """
    )

    # -------------------------------------------------
    # Charts
    # -------------------------------------------------

    ui.section_head("B", "Traffic Distribution")

    chart_col1, chart_col2 = st.columns([2, 3], gap="large")

    with chart_col1:
        st.plotly_chart(
            _traffic_donut(benign_flows, suspicious_flows),
            **ui.stretch(),
        )

    with chart_col2:
        st.plotly_chart(
            _class_bars(result),
            **ui.stretch(),
        )

    # -------------------------------------------------
    # Recent detection records
    # -------------------------------------------------

    ui.section_head("C", "Recent Traffic Records", "first 10")

    display_columns = [
        column for column in [
            "Threat Status",
            "Attack Type",
            "Attack Probability",
            "Classification Confidence"
        ]
        if column in result.columns
    ]

    st.dataframe(
        result[display_columns].head(10),
        hide_index=True,
        column_config=ui.prediction_column_config(),
        **ui.stretch(),
    )

    with st.container(key="go_row"):
        first, _ = st.columns([1, 3])

        with first:
            ui.go_button(
                "Explain predictions",
                "Explainability",
                key="overview_go_explain",
                primary=True,
            )
