"""
MediInsight AI - AI Insight Layer

Generates executive insights and answers questions strictly grounded in the
analytics computed from the user's dataset.

Two modes:

1. LLM mode (optional): any OpenAI-compatible chat completions endpoint.
   Defaults to Alibaba Cloud DashScope (Qwen) to match the hackathon
   ecosystem. Enabled only when an API key is provided via the
   LLM_API_KEY / DASHSCOPE_API_KEY environment variables or Streamlit
   secrets. Only aggregated statistics - never raw patient rows - are sent.

2. Offline mode (default): deterministic, rule-based insights computed
   directly from the analytics context. No network access required, so
   the demo works even without connectivity or an API key.
"""

import json
import math
import re
from datetime import datetime

import numpy as np
import pandas as pd

from prediction import get_daily_counts

DEFAULT_BASE_URL = "https://dashscope-international.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"
LLM_TIMEOUT_SECONDS = 25
MAX_INSIGHTS = 7

INSIGHT_SYSTEM_PROMPT = (
    "You are MediInsight AI, a healthcare operations analytics assistant. "
    "Base every statement strictly on the analytics JSON provided; never invent numbers. "
    "Do not give medical advice. Write 5 to 7 concise, decision-relevant bullet points, "
    "each starting with '- '. Focus on operational insight: demand trends, seasonality, "
    "capacity pressure, cost drivers, readmissions, data quality, and the forecast."
)

QA_SYSTEM_PROMPT = (
    "You are MediInsight AI, a healthcare operations analytics assistant. "
    "Answer strictly and only from the analytics JSON provided. Quote the numbers it "
    "contains. If the data does not cover the question, say so plainly. "
    "Do not give medical advice. Keep answers short."
)

_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[\.\)])\s+")


# ----------------------------------------------------------------------------
# Type conversion helpers
# ----------------------------------------------------------------------------

def _to_native(value):
    """Recursively convert numpy/pandas values to JSON-serializable natives."""
    if isinstance(value, dict):
        return {str(k): _to_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_native(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) else round(number, 2)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d")
    if value is None or value is pd.NA:
        return None
    return value


def _round_or_none(value, digits=1):
    """Round a numeric value, returning None for missing/unparseable input."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return round(number, digits)


def _los_series(df: pd.DataFrame, healthcare_cols: dict):
    """Return length of stay from an explicit column or from admission/discharge dates."""
    if "length_of_stay" in healthcare_cols:
        return pd.to_numeric(df[healthcare_cols["length_of_stay"]], errors="coerce")
    if "admission_date" in healthcare_cols and "discharge_date" in healthcare_cols:
        admission = pd.to_datetime(df[healthcare_cols["admission_date"]], errors="coerce")
        discharge = pd.to_datetime(df[healthcare_cols["discharge_date"]], errors="coerce")
        return (discharge - admission).dt.days
    return None


# ----------------------------------------------------------------------------
# Analytics context (the grounding layer)
# ----------------------------------------------------------------------------

def build_analytics_context(df: pd.DataFrame, healthcare_cols: dict, kpis: dict,
                            cleaning_report=None, forecast=None, anomalies=None) -> dict:
    """
    Compile a compact, JSON-serializable summary of everything the app computed.

    This is the only data the AI layer is allowed to reason about, which
    keeps every generated statement grounded in the user's actual data.
    """
    context = {
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
        },
        "kpis": _to_native(kpis),
    }

    date_column = healthcare_cols.get("admission_date")
    if date_column and date_column in df.columns:
        dates = pd.to_datetime(df[date_column], errors="coerce").dropna()
        if not dates.empty:
            context["dataset"]["date_range"] = (
                f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
            daily = get_daily_counts(df, date_column)
            if daily is not None:
                monthly = daily.resample("MS").sum()
                temporal = {}
                if len(monthly) >= 6:
                    recent = monthly.iloc[-3:].sum()
                    prior = monthly.iloc[-6:-3].sum()
                    if prior > 0:
                        change = (recent - prior) / prior * 100
                        temporal["monthly_change_percent"] = round(float(change), 1)
                        temporal["trend_direction"] = (
                            "up" if change > 3 else "down" if change < -3 else "stable")
                monthly_avg = monthly.mean()
                if monthly_avg and monthly_avg > 0:
                    temporal["peak_month"] = monthly.idxmax().strftime("%B %Y")
                    temporal["peak_month_lift_percent"] = round(
                        float((monthly.max() - monthly_avg) / monthly_avg * 100), 1)
                weekday_avg = daily[daily.index.dayofweek < 5].mean()
                weekend_avg = daily[daily.index.dayofweek >= 5].mean()
                if weekday_avg and weekend_avg:
                    temporal["avg_daily_weekday"] = round(float(weekday_avg), 1)
                    temporal["avg_daily_weekend"] = round(float(weekend_avg), 1)
                if temporal:
                    context["temporal"] = temporal

    # Department statistics
    department_column = healthcare_cols.get("department")
    if department_column and department_column in df.columns:
        los = _los_series(df, healthcare_cols)
        cost_column = healthcare_cols.get("cost")
        stats = []
        for name, group in df.groupby(department_column):
            item = {
                "name": str(name),
                "admissions": int(len(group)),
                "share_percent": round(len(group) / len(df) * 100, 1),
            }
            if los is not None:
                item["avg_los"] = _round_or_none(los.loc[group.index].mean())
            if cost_column and cost_column in df.columns:
                item["avg_cost"] = _round_or_none(
                    pd.to_numeric(group[cost_column], errors="coerce").mean())
            stats.append(item)
        stats.sort(key=lambda s: s["admissions"], reverse=True)
        context["departments"] = stats[:5]

    # Readmission rates overall and by admission type
    readmission_column = healthcare_cols.get("readmission")
    if readmission_column and readmission_column in df.columns:
        flags = df[readmission_column].astype(str).str.lower().isin(["yes", "true", "1"])
        if flags.any():
            section = {"overall_percent": round(float(flags.mean() * 100), 1)}
            type_column = next(
                (c for c in df.columns
                 if str(c).lower() in ("admission_type", "admit_type", "visit_type")),
                None)
            if type_column:
                by_type = {}
                for type_value, group in df.groupby(type_column):
                    group_flags = group[readmission_column].astype(str).str.lower().isin(
                        ["yes", "true", "1"])
                    if len(group) >= 10:
                        by_type[str(type_value)] = round(float(group_flags.mean() * 100), 1)
                if by_type:
                    section["by_admission_type_percent"] = by_type
            context["readmission"] = section

    # Demographics
    age_column = healthcare_cols.get("age")
    if age_column and age_column in df.columns:
        age = pd.to_numeric(df[age_column], errors="coerce")
        if age.notna().any():
            demographics = {"average_age": _round_or_none(age.mean())}
            los = _los_series(df, healthcare_cols)
            if los is not None:
                senior = age >= 65
                if senior.any() and (~senior).any():
                    demographics["share_65_plus_percent"] = _round_or_none(
                        senior.mean() * 100)
                    demographics["avg_los_65_plus"] = _round_or_none(
                        los[senior].mean())
                    demographics["avg_los_under_65"] = _round_or_none(
                        los[~senior].mean())
            context["demographics"] = demographics

    # Cost statistics and the LOS-cost relationship
    cost_column = healthcare_cols.get("cost")
    if cost_column and cost_column in df.columns:
        cost = pd.to_numeric(df[cost_column], errors="coerce").dropna()
        if len(cost) > 0:
            section = {
                "average": _round_or_none(cost.mean()),
                "min": _round_or_none(cost.min()),
                "max": _round_or_none(cost.max()),
            }
            los = _los_series(df, healthcare_cols)
            if los is not None:
                joined = pd.DataFrame({"cost": cost, "los": los}).dropna()
                if len(joined) > 10 and joined["los"].std() > 0:
                    section["los_cost_correlation"] = _round_or_none(
                        joined["cost"].corr(joined["los"]), digits=2)
            context["cost"] = section

    # Data quality
    missing = int(df.isnull().sum().sum())
    quality = {"missing_cells": missing}
    missing_by_column = df.isnull().sum().sort_values(ascending=False)
    missing_by_column = missing_by_column[missing_by_column > 0]
    if len(missing_by_column):
        quality["columns_with_most_missing"] = {
            str(k): int(v) for k, v in missing_by_column.head(3).items()}
    if cleaning_report:
        quality["rows_removed_by_cleaning"] = int(
            cleaning_report.get("rows_removed", 0))
    if df.size:
        quality["completeness_percent"] = round((1 - missing / df.size) * 100, 1)
    context["data_quality"] = quality

    # Forecast summary (if the forecasting module was run)
    if forecast and forecast.get("available"):
        context["forecast"] = {
            "model": forecast["model"],
            "horizon_days": forecast["horizon"],
            "projected_admissions": forecast["next_period_total"],
            "previous_period_admissions": forecast["previous_period_total"],
            "change_percent": forecast.get("change_percent"),
            "validation_mae_per_day": forecast["metrics"]["mae"],
        }

    # Anomaly summary (if the anomaly module was run)
    if anomalies:
        summary = {
            "rule_violations": anomalies["rule_violations"]["total"],
            "record_outliers": anomalies["record_anomalies"].get("n_flagged", 0),
            "volume_anomaly_days": len(anomalies["daily_volume"].get("flagged", [])),
        }
        examples = [rule["description"]
                    for rule in anomalies["rule_violations"]["rules"][:2]]
        for record in anomalies["record_anomalies"].get("anomalies", [])[:3]:
            examples.append(f"row {record['row']}: {'; '.join(record['reasons'])}")
        if examples:
            summary["examples"] = examples[:4]
        context["anomalies"] = summary

    return _to_native(context)


# ----------------------------------------------------------------------------
# Offline insight generation (grounded, deterministic)
# ----------------------------------------------------------------------------

def _offline_insights(context: dict) -> list:
    """Build executive insights from the context using deterministic rules."""
    insights = []

    temporal = context.get("temporal") or {}
    change = temporal.get("monthly_change_percent")
    if change is not None:
        direction = temporal.get("trend_direction", "stable")
        if direction == "up":
            insights.append(
                f"Admissions are trending up: the last 3 months are {change:+.0f}% "
                "versus the previous 3 months, indicating growing operational demand.")
        elif direction == "down":
            insights.append(
                f"Admissions are trending down: the last 3 months are {change:+.0f}% "
                "versus the previous 3 months; capacity pressure may be easing.")
        else:
            insights.append(
                f"Admissions are stable: the last 3 months changed {change:+.0f}% "
                "versus the previous 3 months.")

    if temporal.get("peak_month"):
        lift = temporal.get("peak_month_lift_percent") or 0
        insights.append(
            f"{temporal['peak_month']} shows the highest volume, {lift:+.0f}% above the "
            "monthly average - plan staffing and bed capacity around this seasonal peak.")

    if temporal.get("avg_daily_weekday") is not None and temporal.get("avg_daily_weekend") is not None:
        insights.append(
            f"Admissions average {temporal['avg_daily_weekday']:.1f}/day on weekdays versus "
            f"{temporal['avg_daily_weekend']:.1f}/day on weekends, reflecting elective "
            "scheduling patterns.")

    departments = context.get("departments") or []
    if departments:
        top = departments[0]
        line = (f"{top['name']} is the busiest department with "
                f"{top['share_percent']:.0f}% of admissions")
        with_los = [d for d in departments if d.get("avg_los")]
        if with_los:
            longest = max(with_los, key=lambda d: d["avg_los"])
            line += (f", while {longest['name']} has the longest average stay "
                     f"({longest['avg_los']:.1f} days)")
        insights.append(line + ".")

    cost = context.get("cost") or {}
    correlation = cost.get("los_cost_correlation")
    if correlation is not None and correlation >= 0.5:
        insights.append(
            f"Length of stay is the dominant cost driver (correlation r={correlation:.2f}): "
            "reducing average stay is the highest-leverage lever for controlling "
            "treatment cost.")

    readmission = context.get("readmission") or {}
    if readmission.get("overall_percent") is not None:
        line = f"The readmission rate is {readmission['overall_percent']:.1f}%"
        by_type = readmission.get("by_admission_type_percent") or {}
        if "Emergency" in by_type and "Elective" in by_type:
            line += (f", with emergency admissions at {by_type['Emergency']:.1f}% "
                     f"versus {by_type['Elective']:.1f}% for elective")
        insights.append(line + ".")

    demographics = context.get("demographics") or {}
    if demographics.get("share_65_plus_percent") is not None and demographics.get("avg_los_65_plus"):
        under = demographics.get("avg_los_under_65") or 0
        insights.append(
            f"Patients aged 65+ account for {demographics['share_65_plus_percent']:.0f}% of "
            f"admissions and average {demographics['avg_los_65_plus']:.1f} days of stay "
            f"versus {under:.1f} for younger patients.")

    quality = context.get("data_quality") or {}
    if quality.get("missing_cells"):
        columns = quality.get("columns_with_most_missing") or {}
        column_text = (", ".join(f"{k} ({v})" for k, v in columns.items())
                       if columns else "multiple columns")
        insights.append(
            f"Data quality: {quality['missing_cells']} missing cells, concentrated in "
            f"{column_text}; these gaps may bias averages that skip missing values.")

    if quality.get("rows_removed_by_cleaning"):
        insights.append(
            f"Cleaning removed {quality['rows_removed_by_cleaning']} duplicate or empty "
            "rows from the uploaded file before analysis.")

    forecast = context.get("forecast")
    if forecast:
        line = (f"Forecast: approximately {forecast['projected_admissions']:.0f} admissions "
                f"expected in the next {forecast['horizon_days']} days")
        if forecast.get("change_percent") is not None:
            line += (f" ({forecast['change_percent']:+.0f}% versus the previous "
                     f"{forecast['horizon_days']} days)")
        line += (f"; model error is about +/-{forecast['validation_mae_per_day']:.1f} "
                 "admissions/day.")
        insights.append(line)

    anomalies = context.get("anomalies")
    if anomalies and (anomalies.get("rule_violations") or anomalies.get("record_outliers")):
        insights.append(
            f"Anomaly screening flagged {anomalies.get('rule_violations', 0)} implausible "
            f"values and {anomalies.get('record_outliers', 0)} statistical outlier records - "
            "review these before making decisions from this data.")

    return insights[:MAX_INSIGHTS]


# ----------------------------------------------------------------------------
# LLM transport (OpenAI-compatible chat completions)
# ----------------------------------------------------------------------------

def _call_llm(system_prompt: str, user_prompt: str, llm_config: dict) -> str:
    """POST a chat completion to an OpenAI-compatible endpoint."""
    import requests

    base_url = (llm_config.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {llm_config['api_key']}",
            "Content-Type": "application/json",
        },
        json={
            "model": llm_config.get("model") or DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=LLM_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _split_bullets(text: str) -> list:
    """Extract bullet lines from an LLM response."""
    bullets = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line).strip()
        if len(line) > 10:
            bullets.append(line)
    return bullets


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def generate_insights(context: dict, llm_config=None) -> dict:
    """
    Generate an executive summary of the dataset.

    Uses the LLM when configured; otherwise falls back to the offline
    rule-based analysis. Also falls back offline if the LLM call fails,
    so the demo can never break on stage.
    """
    if llm_config and llm_config.get("api_key"):
        try:
            user_prompt = ("Analytics JSON:\n"
                           + json.dumps(context, indent=1, default=str)
                           + "\n\nWrite the executive insights now.")
            text = _call_llm(INSIGHT_SYSTEM_PROMPT, user_prompt, llm_config)
            bullets = _split_bullets(text)
            if bullets:
                return {"source": "llm", "model": llm_config.get("model"),
                        "insights": bullets[:MAX_INSIGHTS]}
        except Exception as error:
            return {
                "source": "offline",
                "model": None,
                "insights": _offline_insights(context),
                "note": (f"LLM unavailable ({error.__class__.__name__}); "
                         "showing offline analysis."),
            }
    return {"source": "offline", "model": None,
            "insights": _offline_insights(context)}


def answer_question(question: str, context: dict, llm_config=None) -> dict:
    """
    Answer a natural-language question about the dataset.

    Same LLM-or-offline strategy as generate_insights.
    """
    question = (question or "").strip()
    if not question:
        return {"answer": "Please enter a question.", "source": "offline"}

    if llm_config and llm_config.get("api_key"):
        try:
            user_prompt = ("Analytics JSON:\n"
                           + json.dumps(context, indent=1, default=str)
                           + f"\n\nUser question: {question}\n"
                             "Answer concisely using only the data above.")
            text = _call_llm(QA_SYSTEM_PROMPT, user_prompt, llm_config)
            return {"answer": text.strip(), "source": "llm",
                    "model": llm_config.get("model")}
        except Exception as error:
            answer = _offline_answer(question, context)
            return {"answer": answer
                    + f"\n\n(LLM unavailable: {error.__class__.__name__}; "
                      "answered from offline analysis.)",
                    "source": "offline"}

    return {"answer": _offline_answer(question, context), "source": "offline"}


def _offline_answer(question: str, context: dict) -> str:
    """Route a question to the matching statistic in the analytics context."""
    q = question.lower()

    def has(*words):
        return any(word in q for word in words)

    kpis = context.get("kpis") or {}

    if has("hello", "hi ", "hey", "what can you"):
        return ("I can answer questions about this dataset: total records, patients, "
                "departments, length of stay, treatment cost, readmissions, trends, "
                "forecast, anomalies, and data quality. Try asking about any of these.")

    if has("forecast", "predict", "next month", "next week", "future"):
        forecast = context.get("forecast")
        if forecast:
            change = forecast.get("change_percent")
            change_text = f" ({change:+.0f}% versus the previous period)" if change is not None else ""
            return (f"Based on the forecasting model ({forecast['model']}), about "
                    f"{forecast['projected_admissions']:.0f} admissions are projected for the "
                    f"next {forecast['horizon_days']} days{change_text}, with a validation "
                    f"error of about +/-{forecast['validation_mae_per_day']:.1f} admissions/day.")
        return "No forecast is available for this dataset (a date column with sufficient history is required)."

    if has("readmiss", "readmit"):
        readmission = context.get("readmission") or {}
        if readmission.get("overall_percent") is not None:
            line = f"The readmission rate is {readmission['overall_percent']:.1f}% of admissions."
            by_type = readmission.get("by_admission_type_percent") or {}
            if by_type:
                detail = ", ".join(f"{k}: {v:.1f}%" for k, v in by_type.items())
                line += f" By admission type - {detail}."
            return line
        return "No readmission column was detected in this dataset."

    if has("cost", "expense", "charge", "spend"):
        cost = context.get("cost") or {}
        average = cost.get("average")
        if average is not None:
            line = f"Average treatment cost is {average:,.0f}"
            low, high = cost.get("min"), cost.get("max")
            if low is not None and high is not None:
                line += f" (range {low:,.0f} to {high:,.0f})"
            correlation = cost.get("los_cost_correlation")
            if correlation is not None:
                line += f". Cost correlates {correlation:.2f} with length of stay"
            return line + "."
        return "No cost column was detected in this dataset."

    if has("department", "dept", "ward"):
        departments = context.get("departments") or []
        if departments:
            parts = []
            for department in departments[:3]:
                part = f"{department['name']}: {department['share_percent']:.0f}% of admissions"
                if department.get("avg_los"):
                    part += f", avg stay {department['avg_los']:.1f} days"
                parts.append(part)
            return "Top departments - " + "; ".join(parts) + "."
        return "No department column was detected in this dataset."

    if has("stay", "los", "length of"):
        average = kpis.get("average_length_of_stay")
        if average is not None:
            line = f"Average length of stay is {average:.1f} days"
            median = kpis.get("median_length_of_stay")
            if median is not None:
                line += f" (median {median:.1f})"
            return line + "."
        return "Length of stay cannot be computed for this dataset (admission and discharge dates are required)."

    if has("trend", "growth", "season", "month"):
        temporal = context.get("temporal") or {}
        if temporal:
            direction = {"up": "trending up", "down": "trending down"}.get(
                temporal.get("trend_direction"), "stable")
            line = f"Admissions are {direction}"
            change = temporal.get("monthly_change_percent")
            if change is not None:
                line += f" ({change:+.1f}% comparing the last 3 months to the previous 3)"
            if temporal.get("peak_month"):
                line += f". Peak volume occurs in {temporal['peak_month']}"
            return line + "."
        return "Not enough date history to analyze trends for this dataset."

    if has("age", "elderly", "demographic"):
        demographics = context.get("demographics") or {}
        if demographics:
            line = f"Average patient age is {demographics.get('average_age', 0):.1f} years"
            share = demographics.get("share_65_plus_percent")
            if share is not None:
                line += f"; patients 65+ account for {share:.0f}% of admissions"
            return line + "."
        return "No age column was detected in this dataset."

    if has("anomal", "outlier", "unusual", "suspicious", "wrong"):
        anomalies = context.get("anomalies")
        if anomalies:
            line = (f"Anomaly screening flagged {anomalies.get('rule_violations', 0)} "
                    f"implausible values and {anomalies.get('record_outliers', 0)} statistical "
                    f"outlier records, across {anomalies.get('volume_anomaly_days', 0)} "
                    "unusual-volume days.")
            examples = anomalies.get("examples") or []
            if examples:
                line += " Examples: " + "; ".join(examples) + "."
            return line
        return "No anomaly analysis is available for this dataset."

    if has("quality", "missing", "clean", "duplicate"):
        quality = context.get("data_quality") or {}
        return (f"Data quality: {quality.get('missing_cells', 0)} missing cells, "
                f"{quality.get('completeness_percent', 100):.1f}% completeness, "
                f"{quality.get('rows_removed_by_cleaning', 0)} rows removed during cleaning.")

    if has("patient"):
        unique = kpis.get("unique_patients")
        if unique is not None:
            return (f"The dataset contains {unique:,} unique patients across "
                    f"{context['dataset']['rows']:,} admission records.")

    if has("record", "row", "admission", "how many"):
        return (f"The dataset contains {context['dataset']['rows']:,} records across "
                f"{context['dataset']['columns']} columns.")

    return ("I can answer questions about: records, patients, departments, length of stay, "
            "costs, readmissions, trends, forecast, anomalies, and data quality. "
            "(Offline mode covers these topics; rephrase your question using one of them.)")
