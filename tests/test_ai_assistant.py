"""Tests for src/ai_assistant.py - grounded context, insights, and Q&A."""

import json

import pytest

from ai_assistant import (
    build_analytics_context,
    generate_insights,
    answer_question,
)


@pytest.fixture(scope="module")
def context(sample_clean, healthcare_cols, kpis, forecast, anomalies):
    return build_analytics_context(
        sample_clean, healthcare_cols, kpis,
        {"rows_removed": 30}, forecast, anomalies)


def test_context_is_json_serializable(context):
    text = json.dumps(context)
    assert "dataset" in text


def test_context_is_grounded_in_real_numbers(context, sample_clean):
    assert context["dataset"]["rows"] == len(sample_clean)
    assert context["cost"]["los_cost_correlation"] > 0.5
    assert context["forecast"]["horizon_days"] == 30
    assert context["anomalies"]["rule_violations"] > 0


def test_context_contains_no_raw_patient_rows(context):
    """Only aggregates may leave the app for the LLM - privacy by design."""
    serialized = json.dumps(context)
    assert "PAT0" not in serialized, "patient IDs must not appear in the context"


def test_offline_insights_are_substantial(context):
    result = generate_insights(context, llm_config=None)
    assert result["source"] == "offline"
    assert 5 <= len(result["insights"]) <= 7
    for insight in result["insights"]:
        assert len(insight) > 30, "insights should be substantive sentences"


def test_insights_quote_real_numbers(context):
    result = generate_insights(context, llm_config=None)
    joined = " ".join(result["insights"])
    assert any(ch.isdigit() for ch in joined), "insights should reference real metrics"


def test_llm_failure_falls_back_to_offline(context):
    """A broken endpoint must never break the demo - offline fallback kicks in."""
    broken_config = {"api_key": "test-key",
                     "base_url": "http://127.0.0.1:9",  # nothing listens here
                     "model": "test-model"}
    result = generate_insights(context, llm_config=broken_config)
    assert result["source"] == "offline"
    assert result["insights"]
    assert "unavailable" in result.get("note", "")


# ---------------------------------------------------------------------------
# Offline Q&A routing
# ---------------------------------------------------------------------------

def test_qa_readmission(context, kpis):
    answer = answer_question("What is the readmission rate?", context,
                             llm_config=None)
    assert f"{kpis['readmission_rate_percent']:.1f}" in answer["answer"]


def test_qa_readmit_spelling(context):
    """'readmit' and 'readmission' must both route to the readmission branch."""
    answer = answer_question("How often are patients readmitted?", context,
                             llm_config=None)
    assert "readmission rate" in answer["answer"].lower()


def test_qa_cost(context):
    answer = answer_question("What is driving treatment costs?", context,
                             llm_config=None)
    assert "cost" in answer["answer"].lower()


def test_qa_forecast(context):
    answer = answer_question("What is the forecast for next month?", context,
                             llm_config=None)
    assert "admissions" in answer["answer"]


def test_qa_department(context):
    answer = answer_question("Which department is the busiest?", context,
                             llm_config=None)
    assert "Emergency" in answer["answer"]


def test_qa_anomaly(context):
    answer = answer_question("Are there any unusual records?", context,
                             llm_config=None)
    assert "anomal" in answer["answer"].lower()


def test_qa_data_quality(context):
    answer = answer_question("How good is the data quality?", context,
                             llm_config=None)
    assert "missing" in answer["answer"].lower()


def test_qa_empty_question(context):
    answer = answer_question("   ", context, llm_config=None)
    assert "question" in answer["answer"].lower()


def test_qa_unknown_topic_gives_helpful_fallback(context):
    answer = answer_question("What is the weather today?", context,
                             llm_config=None)
    assert "forecast" in answer["answer"] or "question" in answer["answer"].lower()
