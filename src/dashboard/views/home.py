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
        "Identify normal and malicious traffic.",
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


def _is_normal_label(value) -> bool:
    return str(value).strip().lower() in ("normal", "benign", "0")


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


def _build_insights(result, total_flows, normal_flows, attack_flows, attack_rate):
    """Build Binary Detection and Multiclass Classification summary callouts."""

    probs = pd.Series(dtype=float)
    if "Attack Probability" in result.columns:
        probs = pd.to_numeric(result["Attack Probability"], errors="coerce").dropna()

    if attack_flows == 0:
        binary_tone = "lime"
        binary_badge = "ALL CLEAR"
        binary_title = "No malicious flows detected"
        binary_summary = (
            f"All {total_flows:,} analyzed network flows were classified as Normal "
            f"(0.00% threat rate)."
        )
    else:
        binary_tone = "coral"
        binary_badge = "ALERT"
        binary_title = f"{attack_flows:,} ATTACK flow(s) detected"
        binary_summary = (
            f"{attack_flows:,} of {total_flows:,} flows ({attack_rate:.2f}%) were flagged as "
            f"ATTACK, while {normal_flows:,} flows were classified as Normal."
        )

    if not probs.empty:
        mean_prob = float(probs.mean())
        max_prob = float(probs.max())
        high_risk = int((probs >= 0.8).sum())
        binary_meta = (
            f"Mean Attack Prob: {mean_prob:.1%} · Peak: {max_prob:.1%} · "
            f"High-risk (≥80%): {high_risk:,}"
        )
    else:
        binary_meta = f"Normal: {normal_flows:,} · ATTACK: {attack_flows:,}"

    attack_series = result["Attack Type"].fillna("Unknown").astype(str)
    non_normal = attack_series[~attack_series.map(_is_normal_label)]

    conf_series = pd.Series(dtype=float)
    if "Normal Traffic" in result.columns:
        conf_series = pd.to_numeric(result["Normal Traffic"], errors="coerce").dropna()

    if non_normal.empty:
        mc_tone = "cyan"
        mc_badge = "NORMAL"
        mc_title = "Single class: Normal traffic only"
        mc_summary = (
            f"All {total_flows:,} flows mapped to Normal with no specific "
            "attack category identified."
        )
    else:
        counts = non_normal.value_counts()
        distinct_attacks = len(counts)
        top_attack = str(counts.index[0])
        top_count = int(counts.iloc[0])
        top_share = top_count / len(non_normal) * 100
        mc_tone = "violet"
        mc_badge = f"{distinct_attacks} ATTACK TYPE(S)"
        mc_title = f"Dominant threat: {top_attack}"
        mc_summary = (
            f"Identified {distinct_attacks} distinct attack category(s) across "
            f"{len(non_normal):,} attack flows. {top_attack} leads with "
            f"{top_count:,} flows ({top_share:.1f}% of attacks)."
        )

    if not conf_series.empty:
        avg_conf = float(conf_series.mean())
        mc_meta = f"Avg Normal Traffic Confidence: {avg_conf:.1%}"
    else:
        mc_meta = f"Total classes present: {attack_series.nunique()}"

    return (
        {
            "tone": binary_tone,
            "label": "Binary Detection",
            "badge": binary_badge,
            "title": binary_title,
            "summary": binary_summary,
            "meta": binary_meta,
        },
        {
            "tone": mc_tone,
            "label": "Multiclass Classification",
            "badge": mc_badge,
            "title": mc_title,
            "summary": mc_summary,
            "meta": mc_meta,
        },
    )


def _render_automated_insights(result, total_flows, normal_flows, attack_flows, attack_rate):
    binary_card, mc_card = _build_insights(
        result, total_flows, normal_flows, attack_flows, attack_rate
    )

    cards_html = "".join(
        f"""
        <div class="tt-insight">
        <div class="hd {ui.esc(card['tone'])}">
        <span>{ui.esc(card['label'])}</span>
        <span>{ui.esc(card['badge'])}</span>
        </div>
        <div class="bd">
        <div class="title">{ui.esc(card['title'])}</div>
        <p>{ui.esc(card['summary'])}</p>
        <div class="meta">{ui.esc(card['meta'])}</div>
        </div>
        </div>
        """
        for card in (binary_card, mc_card)
    )

    ui.markup(f'<div class="tt-insights">{cards_html}</div>')


def _traffic_donut(normal_flows, attack_flows):
    traffic_data = pd.DataFrame({
        "Traffic Type": ["Normal", "ATTACK"],
        "Count": [normal_flows, attack_flows],
    })

    fig_pie = px.pie(
        traffic_data,
        names="Traffic Type",
        values="Count",
        title="Normal vs ATTACK Traffic",
        hole=0.58,
        color="Traffic Type",
        color_discrete_map={
            "Normal": tokens.LIME,
            "ATTACK": tokens.CORAL,
        },
    )

    fig_pie.update_traces(
        marker=dict(line=dict(color=tokens.INK, width=2.5)),
        textinfo="percent",
        textfont=dict(family=tokens.FONT_MONO, size=13, color=tokens.INK),
        sort=False,
    )

    total = normal_flows + attack_flows

    fig_pie.add_annotation(
        text=f"<b>{total:,}</b><br>flows",
        showarrow=False,
        font=dict(family=tokens.FONT_DISPLAY, size=22, color=tokens.INK),
    )

    fig_pie.update_layout(
        legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
    )

    return tokens.style_figure(fig_pie, height=400)


def _attack_probability_histogram(result):
    hist_df = pd.DataFrame({
        "Attack Probability": pd.to_numeric(
            result["Attack Probability"], errors="coerce"
        ),
        "Status": [
            "Normal" if _is_normal_label(value) else "ATTACK"
            for value in result["Threat Status"]
        ],
    }).dropna(subset=["Attack Probability"])

    fig_hist = px.histogram(
        hist_df,
        x="Attack Probability",
        color="Status",
        nbins=20,
        range_x=[0, 1],
        barmode="stack",
        title="Attack Probability Distribution",
        color_discrete_map={
            "Normal": tokens.LIME,
            "ATTACK": tokens.CORAL,
        },
        category_orders={"Status": ["Normal", "ATTACK"]},
    )

    fig_hist.update_traces(
        marker=dict(line=dict(color=tokens.INK, width=1.5)),
    )

    fig_hist.update_layout(
        xaxis_title="Attack Probability",
        yaxis_title="Flow Count",
        bargap=0.08,
        legend=dict(
            orientation="h",
            y=1.02,
            x=1,
            xanchor="right",
            yanchor="bottom",
            title_text="",
        ),
    )

    return tokens.style_figure(fig_hist, height=400)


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
        "Normal" if _is_normal_label(label) else "Attack"
        for label in attack_data["Attack Type"]
    ]

    # Largest class at the top of the horizontal chart.
    attack_data = attack_data.sort_values("Count", ascending=True)

    fig_bar = px.bar(
        attack_data,
        x="Count",
        y="Attack Type",
        orientation="h",
        title="Flow Count by Attack Type",
        color="Kind",
        color_discrete_map={
            "Normal": tokens.LIME,
            "Attack": tokens.VIOLET,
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
        legend=dict(
            orientation="h",
            y=1.02,
            x=1,
            xanchor="right",
            yanchor="bottom",
            title_text="",
        ),
        yaxis_title=None,
        bargap=0.28,
    )

    height = max(380, 40 * len(attack_data) + 150)

    return tokens.style_figure(fig_bar, height=height)


def _confidence_by_class_bars(result):
    conf_df = pd.DataFrame({
        "Attack Type": result["Attack Type"].fillna("Unknown").astype(str),
        "Normal Traffic": pd.to_numeric(result["Normal Traffic"], errors="coerce"),
    }).dropna(subset=["Normal Traffic"])

    grouped = (
        conf_df.groupby("Attack Type", as_index=False)["Normal Traffic"]
        .mean()
        .rename(columns={"Normal Traffic": "Average Normal Traffic"})
    )

    grouped["Kind"] = [
        "Normal" if _is_normal_label(label) else "Attack"
        for label in grouped["Attack Type"]
    ]
    grouped["Label"] = grouped["Average Normal Traffic"].map(lambda v: f"{v:.3f}")
    grouped = grouped.sort_values("Average Normal Traffic", ascending=True)

    fig_conf = px.bar(
        grouped,
        x="Average Normal Traffic",
        y="Attack Type",
        orientation="h",
        title="Average Normal Traffic Confidence by Attack Type",
        color="Kind",
        color_discrete_map={
            "Normal": tokens.LIME,
            "Attack": tokens.CYAN,
        },
        text="Label",
    )

    fig_conf.update_traces(
        marker=dict(line=dict(color=tokens.INK, width=2)),
        textposition="outside",
        cliponaxis=False,
        textfont=dict(family=tokens.FONT_MONO, size=11, color=tokens.INK),
    )

    fig_conf.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            y=1.02,
            x=1,
            xanchor="right",
            yanchor="bottom",
            title_text="",
        ),
        xaxis_title="Average Normal Traffic Confidence",
        xaxis_range=[0, 1.15],
        yaxis_title=None,
        bargap=0.28,
    )

    height = max(380, 40 * len(grouped) + 150)

    return tokens.style_figure(fig_conf, height=height)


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

    attack_flows = int((
        ~result["Threat Status"].map(_is_normal_label)
    ).sum())

    normal_flows = total_flows - attack_flows

    attack_rate = (
        attack_flows / total_flows * 100
        if total_flows > 0 else 0
    )

    # -------------------------------------------------
    # Automated Insights
    # -------------------------------------------------

    ui.section_head("A", "Automated Insights", "Binary & Multiclass")
    _render_automated_insights(
        result, total_flows, normal_flows, attack_flows, attack_rate
    )

    # KPI band
    ui.section_head("B", "Traffic Analysis Summary")

    ui.markup(
        f"""
        <div class="tt-band">
        <div class="c"><span class="lbl">Total Flows</span><span class="val">{total_flows:,}</span></div>
        <div class="c warn"><span class="lbl">ATTACK Flows</span><span class="val">{attack_flows:,}</span></div>
        <div class="c ok"><span class="lbl">Normal Flows</span><span class="val">{normal_flows:,}</span></div>
        <div class="c hot"><span class="lbl">Threat Rate</span><span class="val">{attack_rate:.2f}<span style="font-size:.5em">%</span></span></div>
        </div>
        """
    )

    # -------------------------------------------------
    # Binary Analysis
    # -------------------------------------------------

    ui.section_head("C", "Binary Analysis", "Normal vs ATTACK")

    bin_col1, bin_col2 = st.columns([2, 3], gap="large")

    with bin_col1:
        st.plotly_chart(
            _traffic_donut(normal_flows, attack_flows),
            **ui.stretch(),
        )

    with bin_col2:
        if "Attack Probability" in result.columns:
            st.plotly_chart(
                _attack_probability_histogram(result),
                **ui.stretch(),
            )
        else:
            st.info("Attack Probability values are not available for histogram display.")

    # -------------------------------------------------
    # Multiclass Analysis
    # -------------------------------------------------

    ui.section_head("D", "Multiclass Analysis", "Attack Type Breakdown")

    mc_col1, mc_col2 = st.columns(2, gap="large")

    with mc_col1:
        st.plotly_chart(
            _class_bars(result),
            **ui.stretch(),
        )

    with mc_col2:
        if "Normal Traffic" in result.columns:
            st.plotly_chart(
                _confidence_by_class_bars(result),
                **ui.stretch(),
            )
        else:
            st.info("Normal Traffic confidence values are not available for chart display.")

    # -------------------------------------------------
    # Preview records sorted by Attack Probability descending
    # -------------------------------------------------

    ui.section_head("E", "Top Risk Traffic Records", "sorted by Attack Probability")

    display_columns = [
        column for column in [
            "Threat Status",
            "Attack Type",
            "Attack Probability",
            "Normal Traffic",
        ]
        if column in result.columns
    ]

    preview_df = result.copy()
    if "Attack Probability" in preview_df.columns:
        preview_df["_sort_prob"] = pd.to_numeric(
            preview_df["Attack Probability"], errors="coerce"
        )
        preview_df = preview_df.sort_values(
            "_sort_prob", ascending=False, na_position="last"
        ).drop(columns=["_sort_prob"])

    st.dataframe(
        preview_df[display_columns].head(10),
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
