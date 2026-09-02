"""Tests for src/anomaly_detection.py - three-layer anomaly screening."""

import numpy as np
import pandas as pd

from anomaly_detection import (
    detect_rule_violations,
    detect_record_anomalies,
    run_anomaly_analysis,
)


def test_rules_catch_planted_sample_errors(anomalies):
    rule_map = {r["key"]: r for r in anomalies["rule_violations"]["rules"]}
    assert rule_map["age_implausible"]["count"] >= 5, "planted age outliers missed"
    assert rule_map["cost_extreme"]["count"] >= 1, "planted cost outliers missed"


def test_rules_catch_negative_age():
    df = pd.DataFrame({
        "age": [45, -5, 60],
        "admission_date": ["2024-01-01"] * 3,
        "discharge_date": ["2024-01-05"] * 3,
        "treatment_cost": [1000, 2000, 3000],
    })
    cols = {"age": "age", "admission_date": "admission_date",
            "discharge_date": "discharge_date", "cost": "treatment_cost"}
    result = detect_rule_violations(df, cols)
    keys = {r["key"] for r in result["rules"]}
    assert "age_implausible" in keys


def test_rules_catch_discharge_before_admission():
    df = pd.DataFrame({
        "admission_date": ["2024-01-10", "2024-01-01"],
        "discharge_date": ["2024-01-05", "2024-01-04"],
    })
    result = detect_rule_violations(df, {"admission_date": "admission_date",
                                         "discharge_date": "discharge_date"})
    rule = next(r for r in result["rules"] if r["key"] == "discharge_before_admission")
    assert rule["count"] == 1


def test_rules_catch_non_positive_cost():
    df = pd.DataFrame({"treatment_cost": [500, -100, 0, 700]})
    result = detect_rule_violations(df, {"cost": "treatment_cost"})
    rule = next(r for r in result["rules"] if r["key"] == "cost_non_positive")
    assert rule["count"] == 2


def test_rules_clean_data_has_no_violations():
    df = pd.DataFrame({
        "age": [40, 50],
        "admission_date": ["2024-01-01", "2024-02-01"],
        "discharge_date": ["2024-01-06", "2024-02-04"],
        "treatment_cost": [10000, 20000],
    })
    cols = {"age": "age", "admission_date": "admission_date",
            "discharge_date": "discharge_date", "cost": "treatment_cost"}
    result = detect_rule_violations(df, cols)
    assert result["total"] == 0


def test_record_anomalies_flag_expected_share(anomalies, sample_clean):
    flagged = anomalies["record_anomalies"]["n_flagged"]
    assert flagged > 0
    assert flagged <= int(len(sample_clean) * 0.05)
    assert anomalies["record_anomalies"]["anomalies"], "top examples should be returned"


def test_record_anomalies_explain_themselves(anomalies):
    for record in anomalies["record_anomalies"]["anomalies"]:
        assert record["reasons"], "every flagged record needs an explanation"


def test_record_anomalies_rejects_small_dataframes():
    df = pd.DataFrame({"a": range(10), "b": range(10, 20)})
    result = detect_record_anomalies(df, {})
    assert result["available"] is False
    assert "reason" in result


def test_daily_volume_analysis_available(anomalies):
    assert anomalies["daily_volume"]["available"]
    flagged = anomalies["daily_volume"]["flagged"]
    for day in flagged:
        assert abs(day["z_score"]) >= anomalies["daily_volume"]["threshold"]


def test_run_anomaly_analysis_summary_totals(anomalies):
    summary = anomalies["summary"]
    expected = (anomalies["rule_violations"]["total"]
                + anomalies["record_anomalies"]["n_flagged"]
                + len(anomalies["daily_volume"]["flagged"]))
    assert summary["total_flagged"] == expected


def test_anomaly_reproducibility(sample_clean, healthcare_cols):
    """Same input, same seed -> identical flags (important for demos)."""
    first = run_anomaly_analysis(sample_clean, healthcare_cols)
    second = run_anomaly_analysis(sample_clean, healthcare_cols)
    assert (first["record_anomalies"]["n_flagged"]
            == second["record_anomalies"]["n_flagged"])
    np.testing.assert_array_equal(
        [a["row"] for a in first["record_anomalies"]["anomalies"]],
        [a["row"] for a in second["record_anomalies"]["anomalies"]])
