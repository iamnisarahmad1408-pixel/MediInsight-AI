"""
MediInsight AI - Intelligent Healthcare Analytics & Decision Support Platform

A Streamlit application for healthcare data analysis and visualization.
"""

import os
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_processing import (
    load_data,
    validate_data,
    clean_data,
    get_string_columns
)
from analytics import (
    calculate_basic_kpis,
    identify_healthcare_columns,
    category_distribution,
    time_based_trends,
    numeric_summary,
    correlation_analysis
)
from prediction import generate_forecast
from anomaly_detection import run_anomaly_analysis
from ai_assistant import (
    build_analytics_context,
    generate_insights,
    answer_question
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="MediInsight AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #0066cc;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .disclaimer {
        background-color: #fff3cd;
        padding: 1rem;
        border-left: 4px solid #ffc107;
        border-radius: 4px;
        margin-bottom: 1.5rem;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 4px solid #0066cc;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "df_original" not in st.session_state:
    st.session_state.df_original = None
if "df_cleaned" not in st.session_state:
    st.session_state.df_cleaned = None
if "validation_report" not in st.session_state:
    st.session_state.validation_report = None
if "cleaning_report" not in st.session_state:
    st.session_state.cleaning_report = None
if "healthcare_cols" not in st.session_state:
    st.session_state.healthcare_cols = {}
if "data_source_key" not in st.session_state:
    st.session_state.data_source_key = None
if "insights_result" not in st.session_state:
    st.session_state.insights_result = None
if "qa_result" not in st.session_state:
    st.session_state.qa_result = None
if "qa_question" not in st.session_state:
    st.session_state.qa_question = None


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_sample_data():
    """Load sample healthcare dataset."""
    sample_path = Path(__file__).parent / "data" / "sample_data" / "healthcare_sample.csv"
    if sample_path.exists():
        return pd.read_csv(sample_path)
    return None


def apply_data_pipeline(df: pd.DataFrame, source_key: str) -> None:
    """Run validation and cleaning, then store results in session state."""
    validation_report = validate_data(df)
    df_cleaned, cleaning_report = clean_data(df)

    if df_cleaned.empty:
        raise ValueError("No valid data rows remain after cleaning. Please check the file contents.")

    st.session_state.df_original = df
    st.session_state.validation_report = validation_report
    st.session_state.df_cleaned = df_cleaned
    st.session_state.cleaning_report = cleaning_report
    st.session_state.healthcare_cols = identify_healthcare_columns(df_cleaned)
    st.session_state.data_source_key = source_key


def process_uploaded_file(uploaded_file, source_key: str) -> bool:
    """Process uploaded file through validation and cleaning."""
    try:
        df = load_data(uploaded_file)
        apply_data_pipeline(df, source_key)
        return True
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return False


def get_llm_config():
    """Resolve optional LLM settings from environment variables or Streamlit secrets."""
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    base_url = os.environ.get(
        "LLM_BASE_URL",
        "https://dashscope-international.aliyuncs.com/compatible-mode/v1")
    model = os.environ.get("LLM_MODEL", "qwen-plus")
    try:
        if not api_key:
            api_key = st.secrets.get("llm_api_key", None)
        base_url = st.secrets.get("llm_base_url", base_url)
        model = st.secrets.get("llm_model", model)
    except Exception:
        pass  # No secrets file configured
    return {"api_key": api_key, "base_url": base_url, "model": model}


@st.cache_data(show_spinner=False)
def compute_forecast(df: pd.DataFrame, date_column: str, horizon: int):
    """Cached wrapper around the forecasting model."""
    return generate_forecast(df, date_column, horizon=horizon)


@st.cache_data(show_spinner=False)
def compute_anomalies(df: pd.DataFrame, healthcare_cols_items: tuple):
    """Cached wrapper around the anomaly analysis."""
    return run_anomaly_analysis(df, dict(healthcare_cols_items))


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("## 🏥 MediInsight AI")
    st.markdown("**Intelligent Healthcare Analytics & Decision Support Platform**")
    
    st.divider()
    
    st.markdown("### 📁 Data Source")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a healthcare dataset",
        type=["csv", "xlsx", "xls"],
        help="Supports CSV and Excel files"
    )
    
    use_sample = st.checkbox("Use sample dataset", value=False)
    
    # Process data (skips re-processing when the same source is already loaded)
    if uploaded_file is not None:
        source_key = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.data_source_key == source_key and st.session_state.df_cleaned is not None:
            pass  # Same file already processed; avoid heavy work on every rerun
        elif process_uploaded_file(uploaded_file, source_key):
            st.success(f"✅ File loaded: {uploaded_file.name}")
    elif use_sample:
        if st.session_state.data_source_key == "sample" and st.session_state.df_cleaned is not None:
            pass  # Sample dataset already loaded
        else:
            sample_df = load_sample_data()
            if sample_df is not None:
                try:
                    apply_data_pipeline(sample_df, "sample")
                    st.success("✅ Sample dataset loaded")
                except Exception as e:
                    st.error(f"Error loading sample dataset: {str(e)}")
            else:
                st.warning("Sample dataset not found")
    
    # Display dataset info if available
    if st.session_state.df_cleaned is not None:
        st.divider()
        st.markdown("### 📊 Dataset Info")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Rows", len(st.session_state.df_cleaned))
        with col2:
            st.metric("Columns", len(st.session_state.df_cleaned.columns))
        
        st.markdown("**Columns:**")
        st.caption(", ".join(st.session_state.df_cleaned.columns.tolist()[:5]) + 
                   ("..." if len(st.session_state.df_cleaned.columns) > 5 else ""))
    
    st.divider()
    st.markdown("### ℹ️ About")
    ai_mode = ("LLM connected" if get_llm_config()["api_key"]
               else "Offline (grounded rules)")
    st.markdown(f"""
    **MediInsight AI** provides healthcare analytics and decision-support insights.
    
    **AI mode:** {ai_mode}
    
    **Developed for:** Alibaba Cloud AI Hackathon Pakistan 2026
    
    **Theme:** AI for Pakistan's Future
    """)


# ============================================================================
# MAIN PAGE
# ============================================================================

# Header
st.markdown('<div class="main-header">🏥 MediInsight AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Intelligent Healthcare Analytics & Decision Support Platform</div>', 
            unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <strong>⚠️ Disclaimer:</strong> This prototype provides data analytics and decision-support 
    insights only. It does not provide medical diagnosis or treatment recommendations. 
    Always consult qualified healthcare professionals for clinical decisions.
</div>
""", unsafe_allow_html=True)

# Check if data is loaded
if st.session_state.df_cleaned is None:
    st.info("👋 Welcome to MediInsight AI! Please upload a healthcare dataset or use the sample dataset to get started.")
    st.stop()

# ============================================================================
# NAVIGATION TABS
# ============================================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📋 Overview",
    "🔍 Data Explorer",
    "📊 Analytics Dashboard",
    "📈 Forecast",
    "🚨 Anomalies",
    "🤖 AI Insights",
    "🧹 Data Quality"
])

# ============================================================================
# TAB 1: OVERVIEW
# ============================================================================

with tab1:
    st.subheader("Dataset Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(st.session_state.df_cleaned))
    with col2:
        st.metric("Total Columns", len(st.session_state.df_cleaned.columns))
    with col3:
        missing_count = st.session_state.df_cleaned.isnull().sum().sum()
        st.metric("Missing Values", int(missing_count))
    with col4:
        duplicate_count = st.session_state.df_cleaned.duplicated().sum()
        st.metric("Duplicate Rows", int(duplicate_count))
    
    # Healthcare KPIs at a glance (only shown when the data supports them)
    kpis = calculate_basic_kpis(st.session_state.df_cleaned)
    glance = []
    if kpis.get("unique_patients") is not None:
        glance.append(("Unique Patients", f"{kpis['unique_patients']:,}"))
    if kpis.get("readmission_rate_percent") is not None:
        glance.append(("Readmission Rate", f"{kpis['readmission_rate_percent']}%"))
    if kpis.get("top_department"):
        glance.append(("Busiest Department", str(kpis["top_department"])))
    gender = kpis.get("gender_distribution") or {}
    gender_total = sum(v for v in gender.values() if pd.notna(v))
    if gender_total > 0:
        top_gender, top_count = max(gender.items(), key=lambda kv: kv[1])
        glance.append(("Gender Split", f"{top_gender} {top_count / gender_total * 100:.0f}%"))
    if glance:
        glance_cols = st.columns(len(glance))
        for col, (label, value) in zip(glance_cols, glance):
            with col:
                st.metric(label, value)
    
    st.divider()
    
    # Dataset preview
    st.markdown("### Dataset Preview")
    st.dataframe(st.session_state.df_cleaned.head(10), width="stretch")
    
    st.divider()
    
    # Column information
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown("### Column Names & Types")
        col_info = pd.DataFrame({
            "Column": st.session_state.df_cleaned.columns,
            "Data Type": st.session_state.df_cleaned.dtypes.astype(str),
            "Non-Null": st.session_state.df_cleaned.count().values
        })
        st.dataframe(col_info, width="stretch", hide_index=True)
    
    with col_right:
        st.markdown("### Data Quality Summary")
        missing_by_col = st.session_state.df_cleaned.isnull().sum()
        missing_by_col = missing_by_col[missing_by_col > 0]
        
        if len(missing_by_col) > 0:
            missing_df = pd.DataFrame({
                "Column": missing_by_col.index,
                "Missing": missing_by_col.values,
                "Percentage": (missing_by_col.values / len(st.session_state.df_cleaned) * 100).round(2)
            })
            st.dataframe(missing_df, width="stretch", hide_index=True)
        else:
            st.success("✅ No missing values detected!")

# ============================================================================
# TAB 2: DATA EXPLORER
# ============================================================================

with tab2:
    st.subheader("Explore Your Data")
    
    df = st.session_state.df_cleaned
    
    # Column selection
    col1, col2 = st.columns([1, 1])
    
    with col1:
        view_type = st.radio("View Type", ["Full Dataset", "Specific Columns", "Statistics"])
    
    with col2:
        if view_type != "Full Dataset":
            selected_cols = st.multiselect("Select columns", df.columns, default=[df.columns[0]])
    
    st.divider()
    
    if view_type == "Full Dataset":
        st.markdown("### Complete Dataset")
        st.dataframe(df, width="stretch")
    
    elif view_type == "Specific Columns":
        if selected_cols:
            st.markdown(f"### Selected Columns ({len(selected_cols)})")
            st.dataframe(df[selected_cols], width="stretch")
    
    elif view_type == "Statistics":
        st.markdown("### Descriptive Statistics")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            stat_col = st.selectbox("Select numeric column", numeric_cols)
            stats = numeric_summary(df, stat_col)
            
            if stats:
                stats_df = pd.DataFrame(list(stats.items()), columns=["Metric", "Value"])
                st.dataframe(stats_df, width="stretch", hide_index=True)
        else:
            st.warning("No numeric columns available for statistics")
    
    st.divider()
    
    # Filtering section
    st.markdown("### Filter Data")
    
    categorical_cols = get_string_columns(df)
    
    if categorical_cols:
        col1, col2 = st.columns([1, 2])
        
        with col1:
            filter_col = st.selectbox("Select column to filter", categorical_cols)
        
        with col2:
            unique_values = df[filter_col].dropna().unique().tolist()
            selected_values = st.multiselect("Select values", unique_values, default=unique_values[:1])
        
        if selected_values:
            filtered_df = df[df[filter_col].isin(selected_values)]
            st.markdown(f"**Filtered Results:** {len(filtered_df)} records")
            st.dataframe(filtered_df, width="stretch")
    
    st.divider()
    
    # Download option
    st.markdown("### Download Data")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name="cleaned_data.csv",
            mime="text/csv"
        )


# ============================================================================
# TAB 3: ANALYTICS DASHBOARD
# ============================================================================

with tab3:
    st.subheader("Interactive Analytics Dashboard")
    
    df = st.session_state.df_cleaned
    healthcare_cols = st.session_state.healthcare_cols
    
    # Calculate KPIs
    kpis = calculate_basic_kpis(df)
    
    # Display KPIs
    st.markdown("### Key Performance Indicators")
    
    kpi_cols = st.columns(4)
    kpi_index = 0
    
    kpi_display = {
        "total_records": ("Total Records", kpis.get("total_records")),
        "unique_patients": ("Unique Patients", kpis.get("unique_patients")),
        "average_length_of_stay": ("Avg Length of Stay (days)", kpis.get("average_length_of_stay")),
        "average_age": ("Average Age", kpis.get("average_age"))
    }
    
    for key, (label, value) in kpi_display.items():
        if value is not None and not pd.isna(value):
            with kpi_cols[kpi_index % 4]:
                st.metric(label, value)
            kpi_index += 1
    
    st.divider()
    
    # Charts section
    col1, col2 = st.columns([1, 1])
    
    # 1. Time Trend Chart
    if healthcare_cols.get("admission_date"):
        with col1:
            st.markdown("### 📈 Admission Trends Over Time")
            try:
                trends = time_based_trends(df, healthcare_cols["admission_date"])
                if not trends.empty:
                    trends_reset = trends.reset_index()
                    trends_reset.columns = ['date', 'count'] if 'count' in trends_reset.columns else ['date', 'metric']
                    
                    fig = px.line(
                        trends_reset,
                        x='date',
                        y=trends_reset.columns[1],
                        title="Records by Date",
                        markers=True
                    )
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No trend data available")
            except Exception as e:
                st.warning(f"Could not generate trend chart: {str(e)}")
    
    # 2. Department Analysis
    if healthcare_cols.get("department"):
        with col2:
            st.markdown("### 🏢 Department Distribution")
            try:
                dept_dist = category_distribution(df, healthcare_cols["department"])
                if not dept_dist.empty:
                    fig = px.bar(
                        dept_dist,
                        x=dept_dist.index,
                        y=dept_dist.values,
                        title="Records by Department",
                        labels={'x': 'Department', 'y': 'Count'}
                    )
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.info("No department data available")
            except Exception as e:
                st.warning(f"Could not generate department chart")
    
    st.divider()
    
    col1, col2 = st.columns([1, 1])
    
    # 3. Categorical Distribution
    with col1:
        st.markdown("### 📊 Categorical Distribution")
        categorical_cols = get_string_columns(df)
        
        if categorical_cols:
            cat_col = st.selectbox("Select categorical column", categorical_cols)
            try:
                dist = category_distribution(df, cat_col)
                fig = px.bar(
                    dist,
                    x=dist.index,
                    y=dist.values,
                    title=f"Distribution of {cat_col}",
                    labels={'x': cat_col, 'y': 'Count'}
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, width="stretch")
            except Exception as e:
                st.warning("Could not generate chart")
        else:
            st.info("No categorical columns available")
    
    # 4. Numeric Analysis (Histogram)
    with col2:
        st.markdown("### 📈 Numeric Distribution")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_cols:
            num_col = st.selectbox("Select numeric column", numeric_cols)
            try:
                fig = px.histogram(
                    df,
                    x=num_col,
                    title=f"Distribution of {num_col}",
                    nbins=30
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, width="stretch")
            except Exception as e:
                st.warning("Could not generate histogram")
        else:
            st.info("No numeric columns available")
    
    st.divider()
    
    # 5. Correlation Heatmap
    st.markdown("### 🔗 Correlation Analysis")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) >= 2:
        try:
            corr_matrix = correlation_analysis(df)
            if corr_matrix is not None:
                fig = px.imshow(
                    corr_matrix,
                    labels=dict(color="Correlation"),
                    title="Feature Correlation Heatmap",
                    color_continuous_scale="RdBu",
                    zmin=-1,
                    zmax=1
                )
                fig.update_layout(height=600)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Insufficient numeric columns for correlation analysis")
        except Exception as e:
            st.warning("Could not generate correlation heatmap")
    else:
        st.info(f"Need at least 2 numeric columns (found {len(numeric_cols)})")


# ============================================================================
# TAB 4: FORECAST
# ============================================================================

with tab4:
    st.subheader("Operational Demand Forecast")

    df = st.session_state.df_cleaned
    healthcare_cols = st.session_state.healthcare_cols
    date_col = healthcare_cols.get("admission_date")

    if not date_col:
        st.info("Admissions forecasting needs a date column (for example 'admission_date'). None was detected in this dataset.")
    else:
        horizon = st.slider("Forecast horizon (days)", 7, 90, 30,
                            help="How far ahead to project daily admission volumes.")
        result = compute_forecast(df, date_col, horizon)

        if not result.get("available"):
            st.warning(f"Forecast not available: {result.get('reason')}")
        else:
            m = result["metrics"]
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Validation error (MAE)", f"±{m['mae']:.1f} /day")
            with col2:
                st.metric("Validation RMSE", f"{m['rmse']:.1f}")
            with col3:
                st.metric(f"Projected next {result['horizon']} days",
                          f"{result['next_period_total']:.0f} admissions")
            with col4:
                if result["change_percent"] is not None:
                    st.metric(f"vs previous {result['horizon']} days",
                              f"{result['change_percent']:+.1f}%")
                else:
                    st.metric("Trend", "n/a")

            hist = result["history"]
            fc = result["forecast"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hist["dates"], y=hist["counts"], mode="lines",
                name="Historical admissions", line=dict(color="#0066cc")))
            fig.add_trace(go.Scatter(
                x=fc["dates"], y=fc["predicted"], mode="lines",
                name="Forecast", line=dict(color="#ff7f0e", dash="dash")))
            fig.add_trace(go.Scatter(
                x=fc["dates"] + list(reversed(fc["dates"])),
                y=fc["upper"] + list(reversed(fc["lower"])),
                fill="toself", fillcolor="rgba(255, 127, 14, 0.15)",
                line=dict(width=0), name="90% prediction interval",
                hoverinfo="skip"))
            fig.update_layout(
                height=450,
                xaxis_title="Date",
                yaxis_title="Admissions per day",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                margin=dict(t=60))
            st.plotly_chart(fig, width="stretch")

            st.caption(
                f"Model: {result['model']}. The model was validated against the most recent "
                f"{m['validation_days']} days of actual data (held out from training): mean "
                f"error ±{m['mae']:.1f} admissions/day. This is a statistical planning aid, "
                "not a clinical prediction.")

# ============================================================================
# TAB 5: ANOMALY DETECTION
# ============================================================================

with tab5:
    st.subheader("Anomaly Detection")

    df = st.session_state.df_cleaned
    healthcare_cols = st.session_state.healthcare_cols
    result = compute_anomalies(df, tuple(sorted(healthcare_cols.items())))

    summary = result["summary"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total findings", summary["total_flagged"])
    with col2:
        st.metric("Rule violations", result["rule_violations"]["total"])
    with col3:
        st.metric("Record outliers", result["record_anomalies"].get("n_flagged", 0))
    with col4:
        st.metric("Unusual-volume days", len(result["daily_volume"].get("flagged", [])))

    st.divider()

    # 1. Plausibility rules
    st.markdown("### Data Plausibility Rules")
    rv = result["rule_violations"]
    if rv["total"] == 0:
        st.success("No clinical plausibility violations detected.")
    else:
        st.warning(f"{rv['total']} values violate clinical plausibility rules and should be reviewed before decisions are made from this data.")
        rules_df = pd.DataFrame([{
            "Rule": r["description"],
            "Count": r["count"],
            "Examples": ", ".join(f"row {e['row']} (value {e['value']})" for e in r["examples"])
        } for r in rv["rules"]])
        st.dataframe(rules_df, width="stretch", hide_index=True)

    st.divider()

    # 2. Daily volume anomalies
    st.markdown("### Daily Volume Anomalies")
    dv = result["daily_volume"]
    if not dv.get("available"):
        st.info("Volume anomaly detection needs a date column with at least a month of history.")
    else:
        series = dv["series"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=series["dates"], y=series["counts"], mode="lines",
            name="Daily admissions", line=dict(color="#0066cc")))
        if dv["flagged"]:
            fig.add_trace(go.Scatter(
                x=[f["date"] for f in dv["flagged"]],
                y=[f["count"] for f in dv["flagged"]],
                mode="markers", name=f"Flagged (|z| ≥ {dv['threshold']})",
                marker=dict(color="red", size=9, symbol="x")))
        fig.update_layout(
            height=400, xaxis_title="Date", yaxis_title="Admissions per day",
            showlegend=True, margin=dict(t=30))
        st.plotly_chart(fig, width="stretch")

        if dv["flagged"]:
            flagged_df = pd.DataFrame(dv["flagged"])
            flagged_df = flagged_df.rename(columns={
                "date": "Date", "count": "Admissions",
                "expected": "Expected (28-day avg)", "z_score": "Z-score"})
            st.dataframe(flagged_df, width="stretch", hide_index=True)
        else:
            st.success("No statistically unusual daily volumes detected.")

    st.divider()

    # 3. Record-level outliers
    st.markdown("### Record-Level Outliers (Isolation Forest)")
    ra = result["record_anomalies"]
    if not ra.get("available"):
        st.info(ra.get("reason", "Record-level outlier detection is not available for this dataset."))
    else:
        st.caption(
            f"Unsupervised Isolation Forest trained on {', '.join(ra['columns_used'])}; "
            f"flags the ~{ra['contamination'] * 100:.0f}% most unusual records. "
            f"Showing the top {len(ra['anomalies'])} by anomaly score.")
        if ra["n_flagged"] > 0:
            anomalies_df = pd.DataFrame([{
                "Row": a["row"],
                "Patient": a["patient"],
                "Anomaly score": a["score"],
                "Why flagged": "; ".join(a["reasons"])
            } for a in ra["anomalies"]])
            st.dataframe(anomalies_df, width="stretch", hide_index=True)
        else:
            st.success("No record-level outliers flagged.")

# ============================================================================
# TAB 6: AI INSIGHTS
# ============================================================================

with tab6:
    st.subheader("AI Insights & Assistant")

    df = st.session_state.df_cleaned
    healthcare_cols = st.session_state.healthcare_cols
    kpis = calculate_basic_kpis(df)
    llm_config = get_llm_config()

    # Ground the AI layer in every analysis the app can compute
    forecast_result = None
    date_col = healthcare_cols.get("admission_date")
    if date_col:
        try:
            forecast_result = compute_forecast(df, date_col, 30)
        except Exception:
            forecast_result = None
    anomaly_result = None
    try:
        anomaly_result = compute_anomalies(df, tuple(sorted(healthcare_cols.items())))
    except Exception:
        anomaly_result = None

    context = build_analytics_context(
        df, healthcare_cols, kpis,
        st.session_state.cleaning_report,
        forecast_result, anomaly_result)

    if llm_config["api_key"]:
        st.success(f"AI assistant connected ({llm_config['model']} via OpenAI-compatible endpoint).")
    else:
        st.info(
            "No LLM API key configured — running in **offline mode**: insights are computed "
            "directly from your data with deterministic rules. To enable the LLM assistant, "
            "set the `LLM_API_KEY` environment variable (e.g. an Alibaba Cloud DashScope "
            "Qwen key) or add `llm_api_key` to `.streamlit/secrets.toml`.")

    if st.button("Generate Executive Summary", type="primary"):
        with st.spinner("Analyzing dataset..." if not llm_config["api_key"]
                        else f"Asking {llm_config['model']}..."):
            st.session_state.insights_result = generate_insights(context, llm_config)

    if st.session_state.insights_result:
        result = st.session_state.insights_result
        source = (f"LLM ({result['model']})" if result["source"] == "llm"
                  else "Offline rule-based analysis")
        st.markdown("### Executive Summary")
        st.caption(f"Source: {source}")
        if result.get("note"):
            st.caption(result["note"])
        for insight in result["insights"]:
            st.markdown(f"- {insight}")

    st.divider()

    st.markdown("### Ask a Question")
    question = st.text_input(
        "Ask anything about this dataset",
        placeholder="e.g. What is driving treatment costs?")
    if st.button("Ask"):
        if question.strip():
            with st.spinner("Thinking..." if llm_config["api_key"] else "Analyzing..."):
                st.session_state.qa_result = answer_question(question, context, llm_config)
                st.session_state.qa_question = question
        else:
            st.session_state.qa_result = {"answer": "Please enter a question first.", "source": "offline"}

    if st.session_state.qa_result:
        qa = st.session_state.qa_result
        st.markdown(f"**Q:** {st.session_state.qa_question}")
        st.markdown(f"**A:** {qa['answer']}")
        qa_source = (f"LLM ({qa.get('model')})" if qa["source"] == "llm"
                     else "Offline analysis")
        st.caption(f"Answer source: {qa_source}")

    st.caption(
        "All answers are grounded strictly in the computed analytics of the uploaded "
        "dataset. This tool does not provide medical advice.")

# ============================================================================
# TAB 7: DATA QUALITY
# ============================================================================

with tab7:
    st.subheader("Data Quality Assessment")
    
    df_original = st.session_state.df_original
    df_cleaned = st.session_state.df_cleaned
    cleaning_report = st.session_state.cleaning_report
    
    # Before and After Comparison
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📊 Original Data")
        st.metric("Total Rows", len(df_original))
        st.metric("Total Columns", len(df_original.columns))
        st.metric("Missing Values", int(df_original.isnull().sum().sum()))
    
    with col2:
        st.markdown("### ✅ After Cleaning")
        st.metric("Total Rows", len(df_cleaned))
        st.metric("Total Columns", len(df_cleaned.columns))
        st.metric("Missing Values", int(df_cleaned.isnull().sum().sum()))
    
    with col3:
        st.markdown("### 📈 Changes")
        if cleaning_report:
            rows_removed = cleaning_report.get("rows_removed", 0)
            st.metric("Rows Removed", rows_removed)
            st.metric("Missing Values Reduced", 
                     int(df_original.isnull().sum().sum() - df_cleaned.isnull().sum().sum()))
    
    st.divider()
    
    # Missing values visualization
    st.markdown("### 📉 Missing Values by Column")
    
    missing_data = df_cleaned.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    
    if len(missing_data) > 0:
        missing_df = pd.DataFrame({
            "Column": missing_data.index,
            "Missing Count": missing_data.values,
            "Percentage": (missing_data.values / len(df_cleaned) * 100).round(2)
        })
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.dataframe(missing_df, width="stretch", hide_index=True)
        
        with col2:
            fig = px.bar(
                missing_df,
                x="Column",
                y="Percentage",
                title="Missing Data Percentage",
                labels={'Percentage': 'Missing %'}
            )
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, width="stretch")
    else:
        st.success("✅ No missing values detected in the dataset!")
    
    st.divider()
    
    # Data type analysis
    st.markdown("### 📋 Column Data Types")
    
    dtype_df = pd.DataFrame({
        "Column": df_cleaned.columns,
        "Data Type": df_cleaned.dtypes.astype(str),
        "Non-Null Count": df_cleaned.count().values
    })
    
    st.dataframe(dtype_df, width="stretch", hide_index=True)
    
    st.divider()
    
    # Cleaning actions performed
    if cleaning_report:
        st.markdown("### 🧹 Cleaning Actions Performed")
        
        for action in cleaning_report.get("actions", []):
            st.markdown(f"✓ {action}")
    
    st.divider()
    
    # Validation report for the file as uploaded
    validation = st.session_state.validation_report
    if validation:
        with st.expander("🧾 Validation Report (as uploaded)"):
            vcol1, vcol2, vcol3 = st.columns(3)
            with vcol1:
                st.metric("Rows Detected", validation.get("total_rows", 0))
            with vcol2:
                st.metric("Duplicate Rows", validation.get("duplicate_rows", 0))
            with vcol3:
                st.metric("Mostly-Empty Columns",
                          len(validation.get("mostly_empty_columns", [])))
            if validation.get("date_columns"):
                st.markdown(f"**Date columns detected:** "
                            f"{', '.join(validation['date_columns'])}")
            if validation.get("mostly_empty_columns"):
                st.markdown(f"**Columns over 90% empty:** "
                            f"{', '.join(validation['mostly_empty_columns'])}")
    
    st.divider()
    
    # Data quality summary
    st.markdown("### 🎯 Quality Summary")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        total_cells = len(df_cleaned) * len(df_cleaned.columns)
        filled_cells = total_cells - int(df_cleaned.isnull().sum().sum())
        completeness = (filled_cells / total_cells * 100) if total_cells > 0 else 100.0
        
        st.metric("Data Completeness", f"{completeness:.1f}%")
    
    with col2:
        duplicate_count = df_cleaned.duplicated().sum()
        st.metric("Duplicate Rows", int(duplicate_count))


# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>🏥 <strong>MediInsight AI</strong> | Developed for Alibaba Cloud AI Hackathon Pakistan 2026</p>
    <p><em>AI for Pakistan's Future</em></p>
</div>
""", unsafe_allow_html=True)
