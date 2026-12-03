import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from src.dashboard.theme import tokens, ui


TOWARDS = "Towards ATTACK"
AWAY = "Away from ATTACK"


def render_local_shap_chart(explanation, max_features=10):
    """Display SHAP contributions for one traffic record."""

    if explanation is None or explanation.empty:
        st.warning("No local SHAP explanation is available.")
        return

    required = ["Feature", "SHAP value"]

    if not all(column in explanation.columns for column in required):
        st.error("Invalid local SHAP explanation format.")
        return

    chart_data = explanation.copy()

    chart_data["SHAP value"] = pd.to_numeric(
        chart_data["SHAP value"], errors="coerce"
    )

    chart_data = chart_data.dropna(subset=["SHAP value"])
    chart_data["Absolute impact"] = chart_data["SHAP value"].abs()

    chart_data = chart_data.nlargest(
        max_features, "Absolute impact"
    ).sort_values("SHAP value", ascending=True)

    # Direction makes the sign readable at a glance and matches the
    # "Direction" column of the detailed table.
    chart_data["Direction"] = np.where(
        chart_data["SHAP value"] >= 0, TOWARDS, AWAY
    )

    hover = ["Value"] if "Value" in chart_data.columns else None

    fig = px.bar(
        chart_data,
        x="SHAP value",
        y="Feature",
        orientation="h",
        title="Feature Contributions for This Prediction",
        color="Direction",
        color_discrete_map={TOWARDS: tokens.CORAL, AWAY: tokens.COBALT},
        category_orders={"Direction": [TOWARDS, AWAY]},
        hover_data=hover,
    )

    fig.update_traces(marker=dict(line=dict(color=tokens.INK, width=2)))

    fig.add_vline(x=0, line_color=tokens.INK, line_width=2)

    fig.update_layout(
        xaxis_title="SHAP value",
        yaxis_title="Network feature",
        bargap=0.3,
        legend=dict(
            orientation="h",
            y=1.02,
            x=1,
            xanchor="right",
            yanchor="bottom",
            title_text="",
        ),
    )

    st.plotly_chart(
        tokens.style_figure(fig, height=max(380, 38 * len(chart_data) + 150)),
        **ui.stretch(),
    )


def render_global_shap_chart(importance, max_features=15):
    """Display global SHAP feature importance."""

    if importance is None or importance.empty:
        st.warning("No global feature importance is available.")
        return

    required = ["Feature", "Mean |SHAP|"]

    if not all(column in importance.columns for column in required):
        st.error("Invalid global SHAP importance format.")
        return

    chart_data = importance.copy()

    chart_data["Mean |SHAP|"] = pd.to_numeric(
        chart_data["Mean |SHAP|"], errors="coerce"
    )

    chart_data = chart_data.dropna(subset=["Mean |SHAP|"])

    chart_data = chart_data.nlargest(
        max_features, "Mean |SHAP|"
    ).sort_values("Mean |SHAP|", ascending=True)

    fig = px.bar(
        chart_data,
        x="Mean |SHAP|",
        y="Feature",
        orientation="h",
        title="Global Network Feature Importance"
    )

    fig.update_traces(
        marker=dict(color=tokens.VIOLET, line=dict(color=tokens.INK, width=2))
    )

    fig.update_layout(
        xaxis_title="Mean absolute SHAP value",
        yaxis_title="Network feature",
        bargap=0.3,
    )

    st.plotly_chart(
        tokens.style_figure(fig, height=max(400, 34 * len(chart_data) + 150)),
        **ui.stretch(),
    )
