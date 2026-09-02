# MediInsight AI

## Intelligent Healthcare Analytics & Decision Support Platform

MediInsight AI is an AI-powered healthcare analytics platform built for the **Alibaba Cloud AI Hackathon Pakistan 2026** under the theme *AI for Pakistan's Future*.

It transforms structured hospital data into actionable insights through interactive dashboards, demand forecasting, anomaly detection, and a grounded natural-language AI assistant.

> **Disclaimer:** MediInsight AI is a decision-support and analytics prototype. It is not intended to diagnose disease, prescribe treatment, or replace healthcare professionals.

---

## Features

| Tab | What it does |
|-----|-------------|
| **Overview** | At-a-glance KPIs — total records, unique patients, readmission rate, busiest department, gender split — plus trend, department, and admission-type charts |
| **Data Quality** | Validation report: missing values, duplicates, column types, and a detailed cleaning log |
| **Exploratory Analysis** | Distribution, categorical, numeric, and correlation views with Plotly charts |
| **Forecast** | Ridge-regression admission demand forecast (7–90 day horizon) with prediction intervals and honest holdout validation (MAE/RMSE/MAPE) |
| **Anomalies** | Three-layer screening — plausibility rules, daily-volume z-scores, and Isolation Forest record outliers with per-record explanations |
| **AI Insights** | One-click executive summary + free-text Q&A, grounded in aggregated analytics only. Connects to an OpenAI-compatible LLM (defaults to Alibaba DashScope Qwen) or falls back to deterministic offline rules when no API key is set |
| **About** | Model descriptions, data-dictionary reference, and LLM connection status |

### Highlights

- **Honest forecasting** — holdout validation window (28–90 days), never evaluated on training data; prediction intervals from residual quantiles.
- **Grounded AI** — the LLM context builder sends only aggregated statistics (counts, rates, trends). Raw patient rows never leave the app.
- **Demo-safe** — offline fallback fires whenever the LLM is absent or unreachable, so the demo never breaks on stage.
- **Real anomaly detection** — catches planted data errors (age 175, negative cost, discharge-before-admission) and multivariate outliers via Isolation Forest.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/your-username/MediInsight-AI.git
cd MediInsight-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**. Check *Use sample dataset* in the sidebar to explore immediately, or upload your own CSV / Excel file.

---

## Architecture

```text
User ──▶ Streamlit App (app.py)
              │
              ├── Data Processing  (src/data_processing.py)
              │     └─ load · validate · clean · detect dates/strings
              │
              ├── Analytics        (src/analytics.py)
              │     └─ column-role detection · KPIs · department/demographics
              │
              ├── Prediction       (src/prediction.py)
              │     └─ Ridge regression · calendar features · holdout validation
              │
              ├── Anomaly Detection(src/anomaly_detection.py)
              │     └─ rule violations · volume z-scores · Isolation Forest
              │
              └── AI Assistant     (src/ai_assistant.py)
                    └─ grounded context builder · LLM transport · offline rules
```

### Module overview

| Module | Responsibility |
|--------|---------------|
| `src/data_processing.py` | File loading (CSV/Excel), validation, cleaning, date-column detection, pandas 2.x/3.x string-dtype compatibility |
| `src/analytics.py` | Healthcare column-role matching, KPI calculation (readmission rate, LOS stats, cost, demographics), department breakdowns |
| `src/prediction.py` | Daily admission counting, Ridge regression with day-of-week / monthly / trend features, StandardScaler, holdout validation, residual-quantile prediction intervals |
| `src/anomaly_detection.py` | Plausibility rules (age 0–120, LOS > 0, cost > 0), rolling 28-day volume z-scores, Isolation Forest (contamination 2%) with per-record z-score explanations |
| `src/ai_assistant.py` | Context builder (aggregates only, privacy by design), OpenAI-compatible `/chat/completions` transport, deterministic offline Q&A routing, 5–7 bullet executive summaries |

---

## Privacy & Data Handling

- The AI context builder (`build_analytics_context`) compiles **only aggregated statistics** — row counts, rates, averages, percentiles, trends.
- **Raw patient rows are never sent to the LLM** or any external service.
- A dedicated test (`test_context_contains_no_raw_patient_rows`) enforces this invariant.
- When no API key is configured, all insights and Q&A run entirely offline using deterministic rules.

---

## LLM Configuration (optional)

The AI assistant works out of the box in offline mode. To connect a live LLM:

| Variable | Purpose | Default |
|----------|---------|---------|
| `LLM_API_KEY` | API key (or `DASHSCOPE_API_KEY`) | *none — offline mode* |
| `LLM_BASE_URL` | OpenAI-compatible base URL | `https://dashscope-international.aliyuncs.com/compatible-mode/v1` |
| `LLM_MODEL` | Model name | `qwen-plus` |

You can also set these in `.streamlit/secrets.toml`:

```toml
llm_api_key = "sk-..."
llm_base_url = "https://dashscope-international.aliyuncs.com/compatible-mode/v1"
llm_model = "qwen-plus"
```

Any OpenAI-compatible endpoint works (Ollama, vLLM, Azure OpenAI, etc.).

---

## Testing

```bash
# Run the full suite (64 tests)
python -m pytest tests/ -v

# Quick smoke check
python -m pytest tests/ -q
```

The test suite covers data processing, analytics, prediction, anomaly detection, the AI assistant (including offline fallback and privacy invariants), and end-to-end Streamlit AppTest flows.

---

## Repository Structure

```text
MediInsight-AI/
├── app.py                        # Streamlit app (7 tabs)
├── requirements.txt              # Pinned dependencies
├── README.md
├── generate_sample_data.py       # Creates the demo CSV with planted errors
├── .gitignore
├── .streamlit/
│   └── config.toml               # Theme and upload limits
├── data/sample_data/
│   └── healthcare_sample.csv     # 1 000-row demo dataset
├── src/
│   ├── __init__.py
│   ├── data_processing.py        # Loading, validation, cleaning
│   ├── analytics.py              # Column detection, KPIs
│   ├── prediction.py             # Demand forecasting
│   ├── anomaly_detection.py      # Rule + ML anomaly screening
│   └── ai_assistant.py           # Grounded AI layer
├── assets/
│   ├── screenshot_overview.png
│   ├── screenshot_forecast.png
│   ├── screenshot_anomalies.png
│   └── screenshot_ai_insights.png
└── tests/
    ├── conftest.py               # Session fixtures, FakeUpload
    ├── test_data_processing.py   # 17 tests
    ├── test_analytics.py         #  6 tests
    ├── test_prediction.py        #  9 tests
    ├── test_anomaly_detection.py # 11 tests
    ├── test_ai_assistant.py      # 15 tests
    └── test_app.py               #  6 AppTest E2E tests
```

---

## Technology Stack

| Library | Version | Role |
|---------|---------|------|
| Python | 3.12 | Runtime |
| Streamlit | 1.62.0 | Web framework |
| pandas | 3.0.5 | Data manipulation |
| NumPy | 2.5.2 | Numerical computing |
| Plotly | 7.0.0 | Interactive charts |
| scikit-learn | 1.9.0 | Ridge regression, Isolation Forest, StandardScaler |
| openpyxl | 3.1.5 | Excel (.xlsx) support |
| requests | 2.34.2 | LLM HTTP transport |

---

## Deployment

### Streamlit Community Cloud (free)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.
3. Create a new app pointing to `app.py` on the `main` branch.
4. (Optional) Add `LLM_API_KEY` in the Streamlit Cloud secrets panel.

### Alibaba Cloud ECS

```bash
# On an ECS instance
git clone <repo-url> && cd MediInsight-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

---

## Screenshots

### Overview Dashboard
![Overview dashboard](assets/screenshot_overview.png)

### Demand Forecast
![Ridge regression forecast with prediction intervals](assets/screenshot_forecast.png)

### Anomaly Detection
![Three-layer anomaly screening](assets/screenshot_anomalies.png)

### AI Executive Summary
![AI-generated executive summary in offline mode](assets/screenshot_ai_insights.png)

---

## Author

**Nisar Ahmad**

Developed for the **Alibaba Cloud AI Hackathon Pakistan 2026**.
