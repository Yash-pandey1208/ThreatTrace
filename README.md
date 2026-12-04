# ThreatTrace

**Autonomous Network Intrusion Forensics & Real-Time Threat Classification Engine**  
**Project 129 — Group Project**

[![GitHub Repository](https://img.shields.io/badge/GitHub-ThreatTrace-181717?logo=github)](https://github.com/Yash-pandey1208/ThreatTrace)
[![Dashboard](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B?logo=streamlit)](https://threattrace-6pjmwwnb77ysgtkn5m5ayj.streamlit.app/)

ThreatTrace is an academic cybersecurity project that uses machine learning to analyse network-flow records and identify potentially malicious traffic. It is developed using the **CICIDS2017 intrusion detection dataset**.

The application provides a Streamlit dashboard where users can upload a CSV file containing already-extracted network-flow features. A FastAPI backend validates the input and runs trained XGBoost models to classify traffic. SHAP-based explainability helps users understand which features contributed to model predictions.

> **Current input scope:** ThreatTrace accepts feature-ready CSV files containing the 65 numeric features expected by the trained models. It does not currently extract those features directly from PCAP files, raw packets, or arbitrary network logs.

## Table of Contents

- [Project Objective](#1-project-objective)
- [Key Features](#2-key-features)
- [Machine Learning Models](#3-machine-learning-models)
- [Technology Stack](#4-technology-stack)
- [Project Architecture](#5-project-architecture)
- [Repository Structure](#6-repository-structure)
- [Dataset](#7-dataset)
- [Input CSV Requirements](#8-input-csv-requirements)
- [Installation](#9-installation)
- [Run ThreatTrace Locally](#10-run-threattrace-locally)
- [Using the Dashboard](#11-using-the-dashboard)
- [API Endpoints](#12-api-endpoints)
- [Data Preparation and Model Training](#13-data-preparation-and-model-training)
- [Run Tests](#14-run-tests)
- [Team Members and Contributions](#15-team-members-and-contributions)
- [Current Limitations and Future Scope](#16-current-limitations-and-future-scope)
- [Deployment](#17-deployment)
- [License](#18-license)

## 1. Project Objective

The objective of ThreatTrace is to help users inspect network-flow data and identify suspicious activity through machine learning. The project aims to:

- Analyse structured network-flow records.
- Distinguish normal (`BENIGN`) traffic from attack traffic.
- Classify traffic into specific categories using a multiclass model.
- Present predictions, confidence information, summaries, and visualisations in a dashboard.
- Explain model predictions using feature-level SHAP analysis.
- Provide a prediction API that can be used by the dashboard or other clients.

## 2. Key Features

- **CSV upload:** Upload a network-traffic CSV file through the Streamlit dashboard.
- **Input validation:** Check that required feature columns are present and contain valid numeric values.
- **Binary detection:** Classify each network-flow record as `BENIGN` or `ATTACK`.
- **Multiclass classification:** Predict a traffic label from the 15 classes supported by the multiclass model.
- **Prediction dashboard:** View prediction results, traffic summaries, and charts.
- **Explainable AI:** Inspect local and global feature contributions using SHAP.
- **Export results:** Download analysed records and their predictions as a CSV file.
- **FastAPI backend:** Submit CSV data for prediction through API endpoints.
- **CSV template:** Download a feature template to help prepare compatible input data.

## 3. Machine Learning Models

| Component | Purpose |
|---|---|
| XGBoost Binary Classifier | Classifies each network-flow record as `BENIGN` or `ATTACK`. |
| XGBoost Multiclass Classifier | Predicts one of the 15 traffic labels supported by the multiclass model, including `BENIGN`. |
| SHAP | Explains how input features contribute to model predictions and provides feature-importance information. |

The trained model artifacts, feature-column lists, metadata, and multiclass label encoder are stored in the `models/` directory.

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Backend API | FastAPI, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Notebooks | Jupyter Notebook |
| Testing | pytest |

## 5. Project Architecture

ThreatTrace uses a CSV-driven workflow:

```text
User uploads a feature-ready CSV
              |
              v
     Streamlit Dashboard
              |
              v
        FastAPI Backend
              |
              v
    CSV and Feature Validation
              |
       +------+------+
       |             |
       v             v
 Binary XGBoost   Multiclass XGBoost
       |             |
       +------+------+
              |
              v
    Predictions and Probabilities
              |
       +------+------+
       |             |
       v             v
 Dashboard Results  SHAP Explanations
       |
       v
   Download Results CSV
```

**Main components**

- **Streamlit Dashboard:** Provides the interface for uploading CSV files and viewing predictions, summaries, charts, and explanations.
- **FastAPI Backend:** Receives uploaded CSV data, validates required features, loads the trained models, and returns predictions.
- **Binary XGBoost Model:** Separates benign traffic from attack traffic.
- **Multiclass XGBoost Model:** Predicts a traffic label from the supported class set.
- **SHAP Explainability:** Provides feature-level explanations and feature-importance information.

For local use, the FastAPI backend and Streamlit dashboard run as two separate services. The dashboard sends prediction requests to the backend.

## 6. Repository Structure

```text
ThreatTrace/
│
├── .streamlit/                  # Streamlit dashboard settings
│
├── data/
│   ├── raw/                     # Original CICIDS2017 CSV files (add locally)
│   └── processed/               # Merged, cleaned, and engineered datasets
│
├── models/
│   ├── XGBoost_Binary/          # Binary XGBoost model and metadata
│   └── xgboost/                 # Multiclass model, encoder, and metadata
│
├── notebooks/                   # EDA, preprocessing, and model training
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_merging_and_eda.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_XGBoost Multiclass.ipynb
│   └── 06_xgboost_binary.ipynb
│
├── src/
│   ├── api/                     # FastAPI application, routes, and schemas
│   ├── dashboard/               # Streamlit app, pages, and UI components
│   ├── explainability/          # SHAP explanation functions
│   ├── models/                  # Reusable model-related modules
│   └── preprocessing/           # Reusable preprocessing modules
│
├── tests/
│   ├── data/                    # Sample CSV used by API tests
│   └── test_api.py              # API tests
│
├── config.yaml                  # Project configuration
├── requirements.txt             # Python dependencies
├── vercel.json                  # Deployment configuration
└── README.md                    # Project documentation
```

The original CICIDS2017 files are not included in the repository and must be added locally to `data/raw/cicids2017/` before rerunning the data-preparation notebooks. The trained model artifacts are included in the repository under `models/`.

## 7. Dataset

ThreatTrace uses the **CICIDS2017 Intrusion Detection Evaluation Dataset** published by the Canadian Institute for Cybersecurity.

- **Dataset:** [CICIDS2017 — Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html)
- **Raw data folder:** `data/raw/cicids2017/`
- **Use in this project:** Network-flow records are merged, explored, cleaned, and prepared for model training.

After downloading and extracting the dataset, place its CSV files in:

```text
data/raw/cicids2017/
```

The raw dataset is not included in this GitHub repository. The notebooks use the local files to generate the processed datasets.

## 8. Input CSV Requirements

The current dashboard and prediction API expect a CSV file containing the **65 numeric features used by the trained models**.

The input file must:

- Include all 65 required feature columns.
- Use feature names that match the model's expected feature list.
- Contain numeric values in the required feature columns.
- Have no missing (`NaN`) or infinite values in the required features.

The columns may appear in a different order. The application arranges them in the model's expected order before prediction.

A CSV template can be downloaded from the dashboard. A sample input file is also available at:

```text
tests/data/test_network_traffic.csv
```

> **Important:** The current version accepts CSV files containing already-extracted network-flow features. It does not directly process raw packet captures (`.pcap`) or convert arbitrary raw network logs into the required 65 features. Feature extraction from raw traffic is a possible future enhancement.

## 9. Installation

### Prerequisites

- Python installed on your system.
- Git installed on your system.
- The ThreatTrace repository cloned locally.
- Trained model files available in the repository's `models/` directory.

### Step 1: Clone the repository

Open PowerShell or a VS Code terminal and run:

```powershell
git clone https://github.com/Yash-pandey1208/ThreatTrace.git
cd ThreatTrace
```

### Step 2: Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

Upgrade pip and install the packages listed in `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The development environment used Scikit-learn 1.9.1. For reliable model loading, use the dependency versions specified in `requirements.txt` and keep the installed Scikit-learn version compatible with the saved model artifacts.

## 10. Run ThreatTrace Locally

ThreatTrace uses two services: a FastAPI backend and a Streamlit dashboard. Start them in **two separate terminals** from the project root. Keep both terminals running while using the local dashboard.

### Terminal 1: Start the FastAPI backend

Activate the virtual environment if it is not already active, then run:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The backend will be available at:

| Service | URL |
|---|---|
| API | http://127.0.0.1:8000/ |
| Health check | http://127.0.0.1:8000/health |
| Interactive API documentation | http://127.0.0.1:8000/docs |

Keep this terminal running.

### Terminal 2: Start the Streamlit dashboard

Open a second terminal in the project directory and activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the dashboard:

```powershell
python -m streamlit run src/dashboard/app.py
```

Open the local URL shown in the terminal. The default Streamlit address is:

```text
http://localhost:8501
```

### Configure the backend URL (if required)

The dashboard connects to `http://127.0.0.1:8000` by default. To use a different API address, set the `THREATTRACE_API_URL` environment variable before starting Streamlit.

**Windows (PowerShell):**

```powershell
$env:THREATTRACE_API_URL="http://127.0.0.1:8000"
```

**Linux / macOS:**

```bash
export THREATTRACE_API_URL="http://127.0.0.1:8000"
```

Then start or restart the Streamlit dashboard in that terminal.

## 11. Using the Dashboard

1. Open the Streamlit dashboard in your browser.
2. Navigate to **Analyze Traffic**.
3. Upload a CSV file containing all required 65 network-flow features.
4. Run the traffic analysis.
5. Review the predicted traffic status and multiclass label.
6. Visit **Overview** to inspect traffic summaries and visualisations.
7. Open **Explainability** to inspect SHAP-based feature explanations.
8. Open **Model Information** to view model details.
9. Download the available analysis results as a CSV file.

The dashboard requires the FastAPI backend to be running and reachable at the configured API URL.

## 12. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Checks that the ThreatTrace API is running. |
| `GET` | `/health` | Returns the API health status. |
| `POST` | `/predict` | Accepts a CSV upload and returns binary and multiclass predictions. |

The `/predict` endpoint accepts the uploaded CSV through the `file` form field. It validates the required 65 features and returns prediction information, including probabilities and multiclass predictions.

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## 13. Data Preparation and Model Training

To reproduce the data-preparation and model-training workflow, open and run the notebooks in this order:

1. `01_data_exploration.ipynb` — Explore the original dataset files.
2. `02_data_merging_and_eda.ipynb` — Merge the CICIDS2017 CSV files and perform exploratory data analysis.
3. `03_data_cleaning.ipynb` — Handle missing values, infinite values, and duplicate records.
4. `04_feature_engineering.ipynb` — Inspect and prepare the features used for modelling.
5. `05_XGBoost Multiclass.ipynb` — Train and evaluate the multiclass XGBoost model.
6. `06_xgboost_binary.ipynb` — Train and evaluate the binary XGBoost model.

### Expected model files

The API and dashboard expect the trained model artifacts in the following locations:

```text
models/
├── XGBoost_Binary/
│   ├── xgboost_binary.json
│   ├── feature_columns.json
│   └── metadata.json
│
└── xgboost/
    ├── xgboost_multiclass.json
    ├── feature_columns.json
    ├── label_encoder.joblib
    └── metadata.json
```

The trained model files are included in the repository. If you retrain the models, save the generated files in the locations expected by the application. In particular, the binary model loader expects the directory name `XGBoost_Binary`.

## 14. Run Tests

From the project root, with the virtual environment activated, run:

```powershell
pytest -q
```

The tests cover the API home route, health route, CSV prediction request, and selected invalid CSV inputs. Prediction tests require the trained model files to be available.

## 15. Team Members and Contributions

ThreatTrace is developed as a group academic project. The contribution areas below are based on the project files and visible repository pull requests.

| Team member | GitHub account | Main contribution area |
|---|---|---|
| Nitin Patel | [@nitin-patel-0907](https://github.com/nitin-patel-0907) | Dataset exploration, data merging, cleaning, feature engineering, and XGBoost binary and multiclass training notebooks ([PRs #1–#5](https://github.com/Yash-pandey1208/ThreatTrace/pulls?q=is%3Apr+author%3Anitin-patel-0907)). |
| Omjee | [@omjee-coderf](https://github.com/omjee-coderf) | Streamlit dashboard, dashboard pages and components, SHAP explainability, and prediction/API integration ([PRs #6–#9](https://github.com/Yash-pandey1208/ThreatTrace/pulls?q=is%3Apr+author%3Aomjee-coderf)). |
| Yash Pandey | [@Yash-pandey1208](https://github.com/Yash-pandey1208) | Repository owner and project maintainer. Add or update the specific development responsibilities here as agreed by the group. |

Contribution history: [Project pull requests](https://github.com/Yash-pandey1208/ThreatTrace/pulls)

This table describes work visible in the public repository. The group can add contributions completed outside GitHub before final submission.

## 16. Current Limitations and Future Scope

### Current limitations

- The current application expects CSV files that already contain the required 65 extracted network-flow features.
- Raw PCAP-to-feature extraction is not integrated.
- Live packet capture and streaming network monitoring are not currently implemented.
- The current model workflow is based on the CICIDS2017 dataset; performance on other network environments requires separate validation.
- The application is an academic prototype and should not be treated as a production network intrusion prevention system.

### Future scope

- Add raw PCAP ingestion and automated network-flow feature extraction.
- Support live network traffic monitoring and streaming analysis.
- Improve evaluation on unseen network environments and additional datasets.
- Further investigate detection of underrepresented attack categories.
- Evaluate additional anomaly-detection approaches.
- Explore optimised model serving and automated incident-report generation.

The original project statement discusses capabilities such as Isolation Forest-based anomaly detection, ONNX INT8 optimisation, and a local language model for forensic summaries. These are proposed future enhancements and are not described as part of the current integrated prediction workflow.

## 17. Deployment

### Live dashboard

The Streamlit dashboard is available at:

**[Open ThreatTrace Dashboard](https://threattrace-6pjmwwnb77ysgtkn5m5ayj.streamlit.app/)**

The local development setup uses a separate FastAPI backend. A public backend/API URL is not listed here; add it once the deployed backend endpoint is confirmed.

| Deployment detail | Information |
|---|---|
| Dashboard hosting | Streamlit Community Cloud URL |
| Dashboard URL | https://threattrace-6pjmwwnb77ysgtkn5m5ayj.streamlit.app/ |
| Local dashboard URL | http://localhost:8501 |
| Local backend URL | http://127.0.0.1:8000 |
| Local API documentation | http://127.0.0.1:8000/docs |
| Backend deployment URL | Add the confirmed public API URL if separately deployed |
| Backend environment variable | `THREATTRACE_API_URL` |

Do not add API keys, passwords, tokens, or other secret values to this README or to the public repository.

## 18. License

No project license is specified in this repository documentation yet. Add a `LICENSE` file and update this section if the group selects a license.
