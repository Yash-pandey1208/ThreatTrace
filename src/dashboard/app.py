"""Main Streamlit entry point for ThreatTrace-129."""

import sys
from pathlib import Path

import streamlit as st


# =====================================================
# 1. PROJECT PATH
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================
# 2. PROJECT IMPORTS
# =====================================================

from src.dashboard.model_service import load_models
from src.dashboard.theme import FAVICON_PATH, inject_theme, ui

from src.dashboard.views.home import render_home
from src.dashboard.views.results import render_results
from src.dashboard.views.explanation import render_explanation
from src.dashboard.views.model_info import render_model_info


# =====================================================
# 3. STREAMLIT CONFIGURATION
# =====================================================

def _page_icon():
    """Use the ThreatTrace mark as favicon, falling back to an emoji."""

    try:
        from PIL import Image

        return Image.open(FAVICON_PATH)

    except Exception:
        return "🛡️"


st.set_page_config(
    page_title="ThreatTrace | Network Threat Intelligence",
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 4. DASHBOARD STYLING
# =====================================================

inject_theme()


# =====================================================
# 5. SESSION STATE
# =====================================================

if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

if "analysis_warnings" not in st.session_state:
    st.session_state["analysis_warnings"] = []

if "global_shap" not in st.session_state:
    st.session_state["global_shap"] = None


# =====================================================
# 6. LOAD TRAINED MODELS
# =====================================================

@st.cache_resource(show_spinner="Loading trained XGBoost models...")
def get_models():
    return load_models()


try:
    models = get_models()

except Exception as error:

    ui.render_brand_only()

    st.error(
        f"Unable to load trained models: {error}"
    )

    st.info(
        """
        Check that these model files exist:

        - models/XGBoost_Binary/xgboost_binary.json
        - models/XGBoost_Binary/feature_columns.json
        - models/XGBoost_Binary/metadata.json
        - models/xgboost/xgboost_multiclass.json
        - models/xgboost/feature_columns.json
        - models/xgboost/metadata.json
        """
    )

    st.stop()


# =====================================================
# 7. TOP NAVIGATION
# =====================================================

PAGES = [
    "Analyze Traffic",
    "Overview",
    "Explainability",
    "Model Information"
]

page = ui.render_topbar(models, PAGES)


# =====================================================
# 8. GET ANALYSIS RESULTS
# =====================================================

result = st.session_state.get("analysis_result")


# =====================================================
# 9. PAGES
# =====================================================

if page == "Analyze Traffic":

    render_results(
        models=models
    )

elif page == "Overview":

    render_home(
        models=models,
        result=result
    )

elif page == "Explainability":

    render_explanation(
        models=models,
        result=result
    )

elif page == "Model Information":

    render_model_info(models)


# =====================================================
# 10. FOOTER
# =====================================================

ui.render_footer(models)
