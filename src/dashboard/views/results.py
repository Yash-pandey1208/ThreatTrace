import streamlit as st
import pandas as pd

from src.dashboard.model_service import analyze_dataframe
from src.dashboard.theme import ui


PREDICTION_COLUMNS = [
    "Threat Status",
    "Attack Type",
    "Attack Probability",
    "Normal Traffic",
    "Predicted Class ID",
]


# Decorative "packet trace" drawn behind the upload slab.
SLAB_ART = """
<div class="tt-slab-art-wrap">
<svg class="tt-slab-art" viewBox="0 0 520 420" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false">
<g opacity="0.7">
<path class="trace" stroke="#17D0E6" d="M-10 372H110L160 322H300L350 272H530"/>
<path class="trace" stroke="#C6F23C" d="M-10 64H70L120 114H230L270 74H410L460 124H530"/>
<path class="trace" stroke="#DCD3FF" d="M250 432V352L290 312V212L330 172V-10"/>
</g>
<path class="pkt" pathLength="600" d="M-10 64H70L120 114H230L270 74H410L460 124H530"/>
<path class="pkt b" pathLength="600" d="M-10 372H110L160 322H300L350 272H530"/>
<circle cx="120" cy="114" r="5" fill="#C6F23C"/>
<circle cx="270" cy="74" r="5" fill="#C6F23C"/>
<circle cx="160" cy="322" r="5" fill="#17D0E6"/>
<circle cx="350" cy="272" r="5" fill="#17D0E6"/>
<circle cx="330" cy="172" r="5" fill="#FF5C47"/>
</svg>
</div>
"""


def _model_facts(models):
    """Real figures from the loaded models for the hero strip."""

    try:
        accuracy = models["binary"]["metadata"].get("test_accuracy")
        classes = models["multiclass"]["metadata"].get("number_of_classes")
        features = len(models["binary"]["features"])
    except (KeyError, TypeError, AttributeError):
        return None, None, None

    return accuracy, classes, features


def _render_hero_text(models):
    accuracy, classes, features = _model_facts(models)

    feature_text = features if features else "65"

    facts = ""

    if accuracy is not None and classes is not None and features:
        facts = f"""
        <dl class="tt-facts">
        <div><dt>Binary test accuracy</dt><dd>{accuracy * 100:.2f}<span class="u">%</span></dd></div>
        <div><dt>Traffic classes</dt><dd>{ui.esc(classes)}</dd></div>
        <div><dt>Flow features</dt><dd>{ui.esc(features)}</dd></div>
        </dl>
        """

    ui.markup(
        f"""
        <section class="tt-hero">
        <div class="tt-eyebrow"><i></i>Network traffic analysis</div>
        <h1>
        <span class="ln">Trace</span>
        <span class="ln in">every <em>flow.</em></span>
        <span class="ln">Name the <mark>threat.</mark></span>
        </h1>
        <p class="sub">Upload a CSV file containing the {ui.esc(feature_text)} engineered network traffic features required by the trained models.</p>
        {facts}
        </section>
        """
    )


def _template_csv(models):
    """Header-only CSV with the exact columns the models expect."""

    try:
        columns = list(models["binary"]["features"])
    except (KeyError, TypeError):
        return None

    return pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8")


def _arrange_for_display(analysis_result):
    """Show prediction columns first. The downloaded CSV is not reordered."""

    leading = [c for c in PREDICTION_COLUMNS if c in analysis_result.columns]
    rest = [c for c in analysis_result.columns if c not in leading]

    return analysis_result[leading + rest]


def _pipeline_state(uploaded, analysed, record_count=None, column_count=None, file_name=None):
    if not uploaded:
        return [
            ("01", "Upload", "Please upload a CSV file to begin traffic analysis.", "active"),
            ("02", "Preview", "Check the first records", "todo"),
            ("03", "Analyze", "Binary and multiclass models", "todo"),
            ("04", "Report", "Results, charts and SHAP", "todo"),
        ]

    detail = f"{record_count:,} records · {column_count} columns"

    return [
        ("01", "Upload", file_name or "File received", "done"),
        ("02", "Preview", detail, "done"),
        ("03", "Analyze", "Binary and multiclass models", "done" if analysed else "active"),
        ("04", "Report", "Results, charts and SHAP", "active" if analysed else "todo"),
    ]


def render_results(models=None):
    """
    Traffic analysis page:
    - Upload network traffic CSV
    - Validate input
    - Analyze traffic using trained models
    - Display predictions
    - Download results
    """

    # -----------------------------------------------------------------
    # Hero: headline on the left, working upload slab on the right
    # -----------------------------------------------------------------

    text_col, slab_col = st.columns([7, 5], gap="large")

    with text_col:
        _render_hero_text(models)

    with slab_col:
        with st.container(key="upload_slab"):

            ui.markup(SLAB_ART)

            _, _, features = _model_facts(models)
            feature_label = f"{features} features" if features else "model features"

            ui.markup(
                f"""
                <div class="tt-slab-head"><span>01 / Upload</span><b>CSV · {ui.esc(feature_label)}</b></div>
                <div class="tt-slab-title">Drop a flow file.</div>
                """
            )

            uploaded_file = st.file_uploader(
                "Upload Network Traffic CSV",
                type=["csv"],
                help="Upload a CSV containing the model's required feature columns.",
                label_visibility="collapsed",
            )

            template = _template_csv(models)

            if template is not None:
                st.download_button(
                    "CSV template",
                    data=template,
                    file_name="threattrace_template.csv",
                    mime="text/csv",
                    key="template_download",
                    help="Header-only CSV containing the exact columns the models require.",
                )

    # -----------------------------------------------------------------
    # Nothing uploaded yet
    # -----------------------------------------------------------------

    if uploaded_file is None:
        ui.pipeline(_pipeline_state(False, False))
        return

    # Read uploaded CSV
    try:
        input_df = pd.read_csv(uploaded_file)

    except Exception as error:
        ui.pipeline(_pipeline_state(False, False))
        st.error(f"Unable to read CSV file: {error}")
        return

    if input_df.empty:
        ui.pipeline(_pipeline_state(False, False))
        st.warning("The uploaded CSV file is empty.")
        return

    analysed = st.session_state.get("analysis_result") is not None

    # -----------------------------------------------------------------
    # Progress strip + preview
    # -----------------------------------------------------------------

    pipeline_slot = st.empty()

    with pipeline_slot.container():
        ui.pipeline(
            _pipeline_state(
                True,
                analysed,
                record_count=len(input_df),
                column_count=input_df.shape[1],
                file_name=uploaded_file.name,
            )
        )

    ui.section_head("02", "Uploaded Data Preview", f"{len(input_df):,} records")

    st.dataframe(input_df.head(10), **ui.stretch())

    # -----------------------------------------------------------------
    # Run analysis
    # -----------------------------------------------------------------

    ui.section_head("03", "Analyze")

    if st.button("Analyze Network Traffic", type="primary"):

        if models is None:
            st.error("Models are not loaded. Please check model configuration.")
            return

        try:
            with st.spinner("Analyzing network traffic..."):

                analysis_result, warnings = analyze_dataframe(
                    input_df,
                    models
                )

            # Store results in session state
            st.session_state["analysis_result"] = analysis_result

            st.session_state["analysis_warnings"] = warnings

            st.session_state["analysis_source"] = uploaded_file.name

            st.success("Traffic analysis completed successfully!")

            # Reflect the new state in the progress strip above.
            with pipeline_slot.container():
                ui.pipeline(
                    _pipeline_state(
                        True,
                        True,
                        record_count=len(input_df),
                        column_count=input_df.shape[1],
                        file_name=uploaded_file.name,
                    )
                )

        except Exception as error:
            st.error(f"Traffic analysis failed: {error}")
            return

    # Display saved results
    analysis_result = st.session_state.get("analysis_result")

    if analysis_result is None:
        return

    # The saved results may belong to a file uploaded earlier.
    source = st.session_state.get("analysis_source")

    if source and source != uploaded_file.name:
        st.warning(
            f"The results below were generated from '{source}'. "
            f"Click Analyze Network Traffic to analyze '{uploaded_file.name}'."
        )

    ui.section_head("04", "Traffic Analysis Results")

    # Display warnings
    warnings = st.session_state.get("analysis_warnings", [])

    if warnings:
        with st.expander("Data Preparation Warnings"):
            for warning in warnings:
                st.warning(str(warning))

    # Display prediction metrics
    total_records = len(analysis_result)

    if "Threat Status" in analysis_result.columns:

        suspicious = int((
            ~analysis_result["Threat Status"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["normal", "benign", "0"])
        ).sum())

        normal = total_records - suspicious

        rate = suspicious / total_records * 100 if total_records else 0

        ui.markup(
            f"""
            <div class="tt-grid" style="--cols: 5fr 3fr 4fr">
            {ui.tile("Suspicious Records", f"{suspicious:,}", tone="coral", size="xl", sub=f"{rate:.2f}% of all records")}
            {ui.tile("Total Records", f"{total_records:,}", tone="lav")}
            {ui.tile("Normal Records", f"{normal:,}", tone="lime")}
            </div>
            <div class="tt-strip">
            {ui.composition_bar([("Suspicious", suspicious, "coral"), ("Normal", normal, "lime")])}
            </div>
            """
        )

    # Results table
    st.write("")

    st.dataframe(
        _arrange_for_display(analysis_result),
        hide_index=True,
        column_config=ui.prediction_column_config(),
        **ui.stretch(),
    )

    # Download results
    csv_data = analysis_result.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Analysis Results",
        data=csv_data,
        file_name="threattrace_analysis_results.csv",
        mime="text/csv"
    )

    # Where to go next
    ui.section_head("05", "Continue")

    with st.container(key="go_row"):
        first, second, _ = st.columns([1, 1, 2])

        with first:
            ui.go_button("Open overview", "Overview", key="go_overview")

        with second:
            ui.go_button(
                "Explain predictions",
                "Explainability",
                key="go_explain",
                primary=True,
            )
