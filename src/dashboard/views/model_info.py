"""Model Information page: saved evaluation results and input features."""

import streamlit as st

from src.dashboard.theme import ui


def _pct(metadata, key):
    """Format a saved 0-1 metric as a percentage, as the original page did."""

    return f"{metadata.get(key, 0) * 100:.2f}"


def _optional_pct(metadata, key):
    value = metadata.get(key)

    if value is None:
        return "N/A", None

    return f"{value * 100:.2f}", "%"


def _optional_ratio(metadata, key):
    value = metadata.get(key)

    return "N/A" if value is None else f"{value:.5f}"


def render_model_info(models):
    """Display metadata and evaluation metrics of both trained models."""

    ui.page_header(
        "04",
        "Model information",
        "Trained <em>model</em> information",
        "Saved evaluation results for the two XGBoost models behind every prediction.",
    )

    binary_metadata = models["binary"]["metadata"]
    multiclass_metadata = models["multiclass"]["metadata"]
    feature_count = len(models["binary"]["features"])

    # -----------------------------------------------------------------
    # Binary model
    # -----------------------------------------------------------------

    f1_value, f1_unit = _optional_pct(binary_metadata, "test_f1")

    binary_tiles = "".join([
        '<div class="span2">'
        + ui.tile("Test Accuracy", _pct(binary_metadata, "test_accuracy"),
                  tone="violet", unit="%", size="xl")
        + "</div>",
        "<div>" + ui.tile("Test Precision", _pct(binary_metadata, "test_precision"),
                          tone="lime", unit="%") + "</div>",
        "<div>" + ui.tile("Test Recall", _pct(binary_metadata, "test_recall"),
                          tone="lav", unit="%") + "</div>",
        "<div>" + ui.tile("Test F1", f1_value, unit=f1_unit) + "</div>",
        "<div>" + ui.tile("ROC AUC", _optional_ratio(binary_metadata, "test_roc_auc")) + "</div>",
    ])

    ui.section_head("A", "Binary XGBoost Model", "BENIGN / ATTACK")

    ui.markup(
        f"""
        <div class="tt-panel">
        <div class="who">
        <h3>Is it an attack?</h3>
        <p>Purpose: Classify network traffic as BENIGN or ATTACK.</p>
        <span class="tt-tag lime">class 0 · BENIGN</span><span class="tt-tag coral">class 1 · ATTACK</span>
        <span class="tt-tag">threshold {ui.esc(binary_metadata.get("threshold", 0.5))}</span>
        </div>
        <div class="tt-tiles">{binary_tiles}</div>
        </div>
        """
    )

    with st.expander("View Binary Model Metadata"):
        st.json(binary_metadata)

    # -----------------------------------------------------------------
    # Multiclass model
    # -----------------------------------------------------------------

    macro_value, macro_unit = _optional_pct(multiclass_metadata, "test_macro_f1")

    multiclass_tiles = "".join([
        '<div class="span2">'
        + ui.tile("Test Accuracy", _pct(multiclass_metadata, "test_accuracy"),
                  tone="cobalt", unit="%", size="xl")
        + "</div>",
        "<div>" + ui.tile("Number of Classes",
                          multiclass_metadata.get("number_of_classes", "N/A"),
                          tone="coral") + "</div>",
        "<div>" + ui.tile("Input Features", len(models["multiclass"]["features"]),
                          tone="lav") + "</div>",
        '<div class="wide">' + ui.tile("Macro F1", macro_value, unit=macro_unit,
                                       sub="Average over all classes, rare attacks included") + "</div>",
    ])

    ui.section_head("B", "Multiclass XGBoost Model", "ATTACK CATEGORY")

    ui.markup(
        f"""
        <div class="tt-panel">
        <div class="who">
        <h3>Which attack is it?</h3>
        <p>Purpose: Identify the predicted category of an attack.</p>
        <span class="tt-tag">best iteration {ui.esc(multiclass_metadata.get("best_iteration", "N/A"))}</span>
        </div>
        <div class="tt-tiles">{multiclass_tiles}</div>
        </div>
        """
    )

    with st.expander("View Multiclass Model Metadata"):
        st.json(multiclass_metadata)

    # -----------------------------------------------------------------
    # Features
    # -----------------------------------------------------------------

    ui.section_head("C", "Model Input Features", f"{feature_count} columns")

    st.write(
        f"Both models use {feature_count} engineered network traffic features."
    )

    with st.expander("Show all model input features"):
        st.code(
            "\n".join(models["binary"]["features"]),
            language="text",
        )

    st.warning(
        "The displayed accuracy and evaluation metrics are "
        "saved model evaluation results. They are not "
        "measurements from the currently uploaded CSV."
    )
