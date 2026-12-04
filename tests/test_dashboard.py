from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard import model_service
from src.dashboard.theme import ui
from src.dashboard.views import explanation, home, results


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = PROJECT_ROOT / "tests" / "data" / "test_network_traffic.csv"
FEATURE_COLUMNS = json.loads(
    (PROJECT_ROOT / "models" / "XGBoost_Binary" / "feature_columns.json").read_text(
        encoding="utf-8"
    )
)


def _sample_analyzed_df() -> pd.DataFrame:
    df = pd.read_csv(TEST_CSV).head(6).copy()
    df["Threat Status"] = ["Normal", "ATTACK", "Normal", "ATTACK", "ATTACK", "Normal"]
    df["Attack Type"] = ["Normal", "DDoS", "Normal", "PortScan", "DDoS", "Normal"]
    df["Attack Probability"] = [0.05, 0.92, 0.12, 0.78, 0.99, 0.01]
    df["Normal Traffic"] = [0.95, 0.88, 0.91, 0.82, 0.96, 0.99]
    df["Predicted Class ID"] = [0, 2, 0, 10, 2, 0]
    return df


def test_brand_and_prediction_column_config():
    brand_html = ui.brand()
    assert "ThreatTrace" in brand_html
    assert "129" not in brand_html

    col_cfg = ui.prediction_column_config()
    assert "Attack Probability" in col_cfg
    assert "Normal Traffic" in col_cfg
    assert "Classification Confidence" not in col_cfg

    assert "Normal Traffic" in results.PREDICTION_COLUMNS
    assert "Classification Confidence" not in results.PREDICTION_COLUMNS


def test_model_service_renames_benign_and_confidence():
    input_df = pd.read_csv(TEST_CSV).head(3)
    models = {
        "binary": {
            "features": FEATURE_COLUMNS,
            "metadata": {"threshold": 0.5},
        }
    }

    fake_response = MagicMock()
    fake_response.json.return_value = {
        "total_records": 3,
        "binary_predictions": [
            [0.9, 0.1],  # Normal
            [0.2, 0.8],  # ATTACK + DDoS
            [0.3, 0.7],  # ATTACK but multiclass decoded BENIGN -> must map to Normal
        ],
        "multiclass_predictions": [0, 2, 0],
        "multiclass_probabilities": [
            [0.95] + [0.0] * 14,
            [0.05, 0.0, 0.85] + [0.0] * 12,
            [0.60] + [0.0] * 14,
        ],
    }

    with patch("src.dashboard.model_service.requests.post", return_value=fake_response), patch(
        "src.dashboard.model_service.decode_multiclass_labels",
        return_value=["BENIGN", "DDoS", "BENIGN"],
    ):
        result, _ = model_service.analyze_dataframe(input_df, models)

    assert list(result["Threat Status"]) == ["Normal", "ATTACK", "ATTACK"]
    assert list(result["Attack Type"]) == ["Normal", "DDoS", "Normal"]
    assert "Normal Traffic" in result.columns
    assert "Classification Confidence" not in result.columns
    assert np.allclose(result["Normal Traffic"].to_numpy(), [0.95, 0.85, 0.60])


def test_home_charts_and_insights():
    df = _sample_analyzed_df()

    binary_card, mc_card = home._build_insights(df, 6, 3, 3, 50.0)
    assert "3" in binary_card["title"]
    assert "ATTACK" in binary_card["summary"]
    assert "Normal" in binary_card["summary"]
    assert "DDoS" in mc_card["title"]
    assert "Normal Traffic" in mc_card["meta"]

    donut = home._traffic_donut(3, 3)
    assert list(donut.data[0].labels) == ["Normal", "ATTACK"]

    hist = home._attack_probability_histogram(df)
    assert len(hist.data) >= 1

    count_bar = home._class_bars(df)
    assert count_bar.data[0].orientation == "h"

    conf_bar = home._confidence_by_class_bars(df)
    assert conf_bar.layout.xaxis.title.text == "Average Normal Traffic Confidence"


def test_apptest_topbar_overview_and_explainability():
    at = AppTest.from_file(str(PROJECT_ROOT / "src" / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Top bar: brand without 129, no Binary/Multiclass status badges, 4 nav options
    non_style_markdown = "\n".join(
        el.value for el in at.markdown if not el.value.lstrip().startswith("<style>")
    )
    assert "ThreatTrace" in non_style_markdown
    assert '<span class="tag">129</span>' not in non_style_markdown
    assert "tt-status" not in non_style_markdown
    assert "tt-chip" not in non_style_markdown
    assert list(at.radio[0].options) == [
        "Analyze Traffic",
        "Overview",
        "Explainability",
        "Model Information",
    ]

    # Populate analysis_result and test Overview
    df = _sample_analyzed_df()
    at.session_state["analysis_result"] = df
    at.radio[0].set_value("Overview").run()
    assert not at.exception

    overview_md = "\n".join(el.value for el in at.markdown)
    assert "Automated Insights" in overview_md
    assert "Binary Analysis" in overview_md
    assert "Multiclass Analysis" in overview_md

    # Preview table should be sorted by Attack Probability descending (0.99 first)
    assert len(at.dataframe) >= 1
    preview_df = at.dataframe[0].value
    assert list(preview_df["Attack Probability"]) == sorted(
        df["Attack Probability"].tolist(), reverse=True
    )
    assert "Normal Traffic" in preview_df.columns

    # Test Explainability with attacks present -> toggle exists and filters to ATTACK rows
    at.radio[0].set_value("Explainability").run()
    assert not at.exception
    assert len(at.toggle) == 1
    assert len(at.selectbox[0].options) == 6

    explain_md = "\n".join(el.value for el in at.markdown)
    assert "Plain-English Takeaway" in explain_md

    at.toggle[0].set_value(True).run()
    assert not at.exception
    # Rows 1, 3, 4 (1-based records 2, 4, 5) are ATTACK
    assert list(at.selectbox[0].options) == [
        "Traffic Record 2 — ATTACK (DDoS)",
        "Traffic Record 4 — ATTACK (PortScan)",
        "Traffic Record 5 — ATTACK (DDoS)",
    ]
    assert at.selectbox[0].value == 1

    # Test Explainability when NO attacks exist -> toggle hidden
    normal_df = df.copy()
    normal_df["Threat Status"] = "Normal"
    normal_df["Attack Type"] = "Normal"
    at.session_state["analysis_result"] = normal_df
    at.run()
    assert not at.exception
    assert len(at.toggle) == 0


def test_takeaway_box_formatting():
    expl = pd.DataFrame({
        "Feature": ["Flow Duration", "Destination Port", "Init_Win_bytes_forward"],
        "Value": [125000.0, 80.0, 256.0],
        "SHAP value": [1.2345, -0.4567, 0.2100],
        "Absolute impact": [1.2345, 0.4567, 0.2100],
    })
    with patch.object(explanation.ui, "markup") as mock_markup:
        explanation.render_takeaway_box(
            expl, "ATTACK", attack_type="DDoS", probability=0.95
        )
    rendered = mock_markup.call_args[0][0]
    assert "Flow Duration" in rendered
    assert "125,000" in rendered
    assert "Destination Port" in rendered
    assert "Init_Win_bytes_forward" in rendered
    assert "pushed the model toward ATTACK" in rendered
    assert "pushed the model toward Normal" in rendered
