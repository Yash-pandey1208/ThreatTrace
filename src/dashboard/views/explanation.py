
import streamlit as st
import pandas as pd

from src.explainability import shap_explainer

from src.dashboard.components.alert_banner import render_alert_banner
from src.dashboard.components.shap_chart import (
    render_local_shap_chart,
    render_global_shap_chart
)
from src.dashboard.theme import ui


# =====================================================
# SHAP CALCULATION HELPERS
# =====================================================

def calculate_local_explanation(model, row, features):
    """
    Calculate SHAP values for one network traffic record.

    Supports both explain_row() and explain_prediction()
    implementations in shap_explainer.py.
    """

    if hasattr(shap_explainer, "explain_row"):

        output = shap_explainer.explain_row(
            model,
            row,
            features,
            class_index=1
        )

    elif hasattr(shap_explainer, "explain_prediction"):

        output = shap_explainer.explain_prediction(
            model,
            row,
            feature_names=features,
            class_index=1
        )

    else:
        raise AttributeError(
            "No supported local SHAP function was found "
            "in shap_explainer.py."
        )

    # Some implementations return (DataFrame, expected_value).
    if isinstance(output, tuple):
        output = output[0]

    if not isinstance(output, pd.DataFrame):
        raise TypeError("SHAP explanation must be a pandas DataFrame.")

    output = output.copy()

    # Standardize column names for the dashboard.
    output = output.rename(
        columns={
            "SHAP Value": "SHAP value",
            "Absolute Impact": "Absolute impact",
            "Feature Value": "Value"
        }
    )

    required = ["Feature", "SHAP value"]

    if not all(column in output.columns for column in required):
        raise ValueError(
            "The local SHAP result is missing required columns."
        )

    output["SHAP value"] = pd.to_numeric(
        output["SHAP value"],
        errors="coerce"
    )

    output = output.dropna(subset=["SHAP value"])

    if "Absolute impact" not in output.columns:
        output["Absolute impact"] = output["SHAP value"].abs()

    if "Value" not in output.columns:
        output["Value"] = None

    output["Absolute impact"] = output["SHAP value"].abs()

    return output.sort_values(
        "Absolute impact",
        ascending=False
    ).reset_index(drop=True)


def calculate_global_explanation(model, sample, features):
    """
    Calculate global SHAP feature importance.

    Supports explain_global() and
    get_global_feature_importance().
    """

    if hasattr(shap_explainer, "explain_global"):

        importance = shap_explainer.explain_global(
            model,
            sample,
            features
        )

    elif hasattr(shap_explainer, "get_global_feature_importance"):

        importance = shap_explainer.get_global_feature_importance(
            model,
            sample,
            feature_names=features,
            max_samples=500
        )

    else:
        raise AttributeError(
            "No supported global SHAP function was found."
        )

    if not isinstance(importance, pd.DataFrame):
        raise TypeError(
            "Global SHAP importance must be a pandas DataFrame."
        )

    importance = importance.copy()

    importance = importance.rename(
        columns={
            "SHAP Importance": "Mean |SHAP|"
        }
    )

    if not all(
        column in importance.columns
        for column in ["Feature", "Mean |SHAP|"]
    ):
        raise ValueError(
            "Global SHAP result is missing required columns."
        )

    importance["Mean |SHAP|"] = pd.to_numeric(
        importance["Mean |SHAP|"],
        errors="coerce"
    )

    importance = importance.dropna(
        subset=["Mean |SHAP|"]
    )

    return importance.sort_values(
        "Mean |SHAP|",
        ascending=False
    ).reset_index(drop=True)


# =====================================================
# PLAIN-LANGUAGE LOCAL EXPLANATION
# =====================================================

def _is_attack_status(threat_status) -> bool:
    return str(threat_status).strip().lower() not in ("benign", "normal", "0")


def _format_feature_value(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)

    if num == 0:
        return "0"
    if abs(num - round(num)) < 1e-9 and abs(num) < 1e12:
        return f"{int(round(num)):,}"
    if abs(num) >= 100:
        return f"{num:,.2f}"
    if abs(num) >= 1:
        return f"{num:.3f}"
    return f"{num:.4g}"


def _join_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def render_takeaway_box(
    explanation: pd.DataFrame,
    threat_status: str,
    attack_type: str | None = None,
    probability=None,
) -> None:
    """Render a plain-English takeaway summarizing the top 3 SHAP features."""

    top_features = explanation.head(3)
    if top_features.empty:
        return

    is_attack = _is_attack_status(threat_status)
    tone_class = "attack" if is_attack else "normal"
    prob_text = ui.percent(probability) if probability is not None else "N/A"

    feature_names = [f"<b>{ui.esc(row['Feature'])}</b>" for _, row in top_features.iterrows()]
    joined_features = _join_names(feature_names)

    if is_attack:
        attack_clean = str(attack_type or "").strip()
        if attack_clean and attack_clean.lower() not in ("unknown", "normal", "benign"):
            verdict_lead = (
                f"This record was flagged as <b>ATTACK</b> ({ui.esc(attack_clean)}) "
                f"with an attack probability of <b>{ui.esc(prob_text)}</b>."
            )
        else:
            verdict_lead = (
                f"This record was flagged as <b>ATTACK</b> "
                f"with an attack probability of <b>{ui.esc(prob_text)}</b>."
            )
    else:
        verdict_lead = (
            f"This record was classified as <b>Normal</b> "
            f"with an attack probability of <b>{ui.esc(prob_text)}</b>."
        )

    lead_html = (
        f"{verdict_lead} The prediction was primarily driven by "
        f"{joined_features}."
    )

    bullets = []
    for _, item in top_features.iterrows():
        feat = ui.esc(item["Feature"])
        val_text = ui.esc(_format_feature_value(item.get("Value")))
        shap_val = float(item["SHAP value"])
        if shap_val > 0:
            direction = "pushed the model toward ATTACK"
        elif shap_val < 0:
            direction = "pushed the model toward Normal (away from ATTACK)"
        else:
            direction = "had a neutral effect on the prediction"

        bullets.append(
            f"<li><b>{feat}</b> (value: <code>{val_text}</code>) "
            f"{direction} (<code>SHAP {shap_val:+.4f}</code>).</li>"
        )

    ui.markup(
        f"""
        <div class="tt-takeaway {tone_class}" role="region" aria-label="Plain-English SHAP takeaway">
        <div class="hd">Plain-English Takeaway · Top {len(top_features)} SHAP Drivers</div>
        <p class="lead">{lead_html}</p>
        <ul>{"".join(bullets)}</ul>
        </div>
        """
    )


def _signal_list(title, css_class, symbol, items, empty_message):
    """HTML list of features and their SHAP contributions."""

    if items.empty:
        body = f'<div class="none">{ui.esc(empty_message)}</div>'

    else:
        rows = "".join(
            f"<li><b>{ui.esc(item['Feature'])}</b>"
            f"<code>{item['SHAP value']:+.4f}</code></li>"
            for _, item in items.iterrows()
        )

        body = f"<ul>{rows}</ul>"

    return (
        f'<div class="tt-signal {css_class}">'
        f'<div class="hd"><span>{ui.esc(title)}</span><span aria-hidden="true">{symbol}</span></div>'
        f"{body}"
        "</div>"
    )


def create_directional_summary(explanation, predicted_status):
    """
    Explain whether individual feature contributions
    push the binary model towards or away from ATTACK.

    Assumes the binary model's positive class is ATTACK (class 1).
    Positive SHAP values push the ATTACK-class model output higher.
    Negative SHAP values push it lower.
    """

    attack_features = explanation[
        explanation["SHAP value"] > 0
    ].head(3)

    benign_features = explanation[
        explanation["SHAP value"] < 0
    ].head(3)

    ui.subheading("What influenced this prediction?")

    st.write(
        f"The binary model classified this traffic record as "
        f"**{predicted_status}**."
    )

    col1, col2 = st.columns(2)

    with col1:
        ui.markup(
            _signal_list(
                "Features pushing towards ATTACK",
                "up",
                "▲",
                attack_features,
                "No positive SHAP contributions were found "
                "among the displayed features.",
            )
        )

    with col2:
        ui.markup(
            _signal_list(
                "Features pushing away from ATTACK",
                "down",
                "▼",
                benign_features,
                "No negative SHAP contributions were found "
                "among the displayed features.",
            )
        )

    st.caption(
        "Positive SHAP values push the binary model's ATTACK-class "
        "output higher. Negative values push it lower. These values "
        "describe model influence, not proof of malicious activity."
    )


def _render_verdict(threat_status, attack_type, probability):
    """Large status / attack type / probability readout for one record."""

    is_benign = threat_status.strip().lower() in ["benign", "normal", "0"]

    status_class = "benign" if is_benign else "attack"

    meter = ""
    probability_text = "N/A"

    if probability is not None:

        try:
            value = float(probability)

            if 0 <= value <= 1:
                value *= 100

            probability_text = f"{value:.2f}%"

            width = max(0.0, min(value, 100.0))

            hot = "" if is_benign else " hot"

            meter = (
                f'<div class="tt-meter{hot}" role="img" '
                f'aria-label="Attack probability {probability_text}">'
                f'<i style="width:{width:.2f}%"></i></div>'
            )

        except (ValueError, TypeError):
            probability_text = "N/A"

    ui.markup(
        f"""
        <div class="tt-verdict">
        <div class="{status_class}"><span class="lbl">Threat Status</span><span class="big">{ui.esc(threat_status)}</span></div>
        <div><span class="lbl">Predicted Attack Type</span><span class="big" style="font-size:clamp(1.5rem,2.6vw,2.4rem)">{ui.esc(attack_type)}</span></div>
        <div><span class="lbl">Attack Probability</span><div><span class="big">{ui.esc(probability_text)}</span>{meter}</div></div>
        </div>
        """
    )


# =====================================================
# MAIN EXPLAINABILITY PAGE
# =====================================================

def render_explanation(models=None, result=None):

    ui.page_header(
        "03",
        "Explainability",
        "Explainable AI \u2014 <em>SHAP</em> analysis",
        "Understand why ThreatTrace classified a network flow "
        "as normal or malicious.",
    )

    # -------------------------------------------------
    # CHECK ANALYSIS RESULTS
    # -------------------------------------------------

    if result is None or result.empty:

        ui.empty_state(
            "No analysis results are available. "
            "Go to Analyze Traffic and upload a CSV file first.",
            symbol="?",
        )

        ui.go_button(
            "Go to Analyze Traffic",
            "Analyze Traffic",
            key="explain_go_analyze",
            primary=True,
        )

        return

    if models is None or "binary" not in models:

        st.error("The binary XGBoost model is not available.")
        return

    # -------------------------------------------------
    # EXTRACT BINARY MODEL
    # -------------------------------------------------

    try:
        binary_model = models["binary"]["booster"]
        features = models["binary"]["features"]

    except (KeyError, TypeError) as error:

        st.error(f"Could not access the binary model: {error}")
        return

    # Verify the original model features exist.
    missing_features = [
        column for column in features
        if column not in result.columns
    ]

    if missing_features:

        st.error(
            f"{len(missing_features)} required model features "
            "are missing from the analysis results."
        )
        return

    # -------------------------------------------------
    # PREPARE FEATURE DATA
    # -------------------------------------------------

    feature_data = result.loc[:, features].copy()

    feature_data = feature_data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    feature_data = (
        feature_data
        .replace(
            [float("inf"), float("-inf")],
            float("nan")
        )
        .fillna(0.0)
    )

    # -------------------------------------------------
    # SECTION 1: SELECT TRAFFIC RECORD
    # -------------------------------------------------

    ui.section_head("01", "Individual Prediction Explanation")

    all_indices = list(range(len(result)))
    if "Threat Status" in result.columns:
        attack_indices = [
            idx for idx, status in enumerate(result["Threat Status"])
            if _is_attack_status(status)
        ]
    else:
        attack_indices = []

    available_indices = all_indices
    if attack_indices:
        attack_only = st.toggle(
            f"Show ATTACK records only ({len(attack_indices):,} of {len(result):,})",
            value=False,
            key="shap_attack_only",
        )
        if attack_only:
            available_indices = attack_indices

    if (
        "shap_selected_row" in st.session_state
        and st.session_state["shap_selected_row"] not in available_indices
    ):
        st.session_state["shap_selected_row"] = available_indices[0]

    def _format_record(index: int) -> str:
        row = result.iloc[index]
        status = row.get("Threat Status")
        attack = row.get("Attack Type")
        if status is not None and attack is not None:
            return f"Traffic Record {index + 1} — {status} ({attack})"
        return f"Traffic Record {index + 1}"

    selected_row = st.selectbox(
        "Select a traffic record",
        options=available_indices,
        format_func=_format_record,
        key="shap_selected_row"
    )

    selected_data = result.iloc[selected_row]

    threat_status = str(
        selected_data.get("Threat Status", "Unknown")
    )

    attack_type = str(
        selected_data.get("Attack Type", "Unknown")
    )

    probability = selected_data.get(
        "Attack Probability",
        None
    )

    render_alert_banner(threat_status)

    _render_verdict(threat_status, attack_type, probability)

    # -------------------------------------------------
    # SECTION 2: LOCAL SHAP EXPLANATION
    # -------------------------------------------------

    ui.section_head("02", "Local SHAP Explanation")

    st.write(
        "This explanation shows how individual network features "
        "influenced the selected traffic record's prediction."
    )

    row_data = feature_data.iloc[[selected_row]]

    try:

        with st.spinner("Calculating individual SHAP values..."):

            explanation = calculate_local_explanation(
                binary_model,
                row_data,
                features
            )

        if explanation.empty:

            st.warning("No SHAP values were returned.")

        else:

            # Plain-English takeaway summarizing top 3 SHAP drivers.
            render_takeaway_box(
                explanation,
                threat_status,
                attack_type=attack_type,
                probability=probability,
            )

            # Plain-language directional explanation.
            create_directional_summary(
                explanation,
                threat_status
            )

            # SHAP feature contribution chart.
            ui.subheading("Feature Contribution Chart")

            render_local_shap_chart(
                explanation,
                max_features=10
            )

            # Detailed numerical explanation.
            ui.subheading("Detailed SHAP Values")

            detailed_table = explanation.copy()

            detailed_table = detailed_table.rename(
                columns={
                    "Value": "Feature Value"
                }
            )

            detailed_table["Direction"] = detailed_table[
                "SHAP value"
            ].apply(
                lambda value:
                    "Towards ATTACK"
                    if value > 0
                    else (
                        "Away from ATTACK"
                        if value < 0
                        else "Neutral"
                    )
            )

            display_columns = [
                column for column in [
                    "Feature",
                    "Feature Value",
                    "SHAP value",
                    "Absolute impact",
                    "Direction"
                ]
                if column in detailed_table.columns
            ]

            with st.expander("View detailed feature contributions"):

                st.dataframe(
                    detailed_table[display_columns],
                    hide_index=True,
                    **ui.stretch(),
                )

    except Exception as error:

        st.error(
            f"Individual SHAP calculation failed: {error}"
        )

    # -------------------------------------------------
    # SECTION 3: GLOBAL SHAP IMPORTANCE
    # -------------------------------------------------

    ui.section_head("03", "Global Feature Importance")

    st.write(
        "Global SHAP identifies the network features that have "
        "the greatest overall influence across the analyzed traffic."
    )

    max_rows = min(200, len(feature_data))

    if max_rows == 0:
        st.info("No traffic records are available for global analysis.")
        return

    sample_size = st.slider(
        "Number of records for global SHAP analysis",
        min_value=1,
        max_value=max_rows,
        value=min(50, max_rows),
        step=1,
        key="global_shap_sample_size"
    )

    if st.button(
        "Calculate Global SHAP Importance",
        type="primary"
    ):

        try:

            sample = feature_data.sample(
                n=sample_size,
                random_state=42
            )

            with st.spinner(
                "Calculating global SHAP importance..."
            ):

                importance = calculate_global_explanation(
                    binary_model,
                    sample,
                    features
                )

            st.session_state["global_shap"] = importance

            st.success(
                "Global SHAP feature importance calculated successfully."
            )

        except Exception as error:

            st.error(
                f"Global SHAP calculation failed: {error}"
            )

    # Display global results if already calculated.
    importance = st.session_state.get("global_shap")

    if importance is not None:

        ui.subheading("Top 15 Important Network Features")

        render_global_shap_chart(
            importance,
            max_features=15
        )

        with st.expander("View global feature importance values"):

            st.dataframe(
                importance,
                hide_index=True,
                **ui.stretch(),
            )

    # -------------------------------------------------
    # EXPLANATION NOTE
    # -------------------------------------------------

    st.caption(
        "ThreatTrace uses SHAP to explain its binary XGBoost model. "
        "SHAP values show how features influence the model output. "
        "They do not establish causation or independently confirm "
        "that network traffic is malicious."
    )
