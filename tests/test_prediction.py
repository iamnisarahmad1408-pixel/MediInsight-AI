"""Tests for src/prediction.py - demand forecasting."""

import pandas as pd

from prediction import generate_forecast, get_daily_counts


def test_forecast_available_on_sample(forecast):
    assert forecast["available"], forecast.get("reason")
    assert forecast["horizon"] == 30
    assert len(forecast["forecast"]["dates"]) == 30


def test_forecast_has_honest_validation(forecast):
    metrics = forecast["metrics"]
    assert metrics["mae"] > 0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["validation_days"] >= 28


def test_forecast_intervals_bracket_predictions(forecast):
    fc = forecast["forecast"]
    assert all(lower <= predicted <= upper
               for lower, predicted, upper
               in zip(fc["lower"], fc["predicted"], fc["upper"]))


def test_forecast_period_totals(forecast):
    assert forecast["next_period_total"] > 0
    assert forecast["previous_period_total"] > 0
    assert forecast["change_percent"] is not None


def test_forecast_horizon_is_clamped(sample_clean, healthcare_cols):
    result = generate_forecast(sample_clean, healthcare_cols["admission_date"],
                               horizon=5000)
    assert result["available"]
    assert result["horizon"] == 365


def test_forecast_rejects_short_history():
    df = pd.DataFrame({
        "admission_date": pd.date_range("2024-01-01", periods=30, freq="D"),
    })
    result = generate_forecast(df, "admission_date", horizon=7)
    assert result["available"] is False
    assert "history" in result["reason"]


def test_forecast_rejects_constant_series():
    df = pd.DataFrame({
        "admission_date": [d for d in pd.date_range("2024-01-01", periods=120, freq="D")
                           for _ in range(5)],
    })
    result = generate_forecast(df, "admission_date", horizon=7)
    assert result["available"] is False


def test_forecast_missing_date_column():
    df = pd.DataFrame({"age": [1, 2, 3]})
    result = generate_forecast(df, None, horizon=7)
    assert result["available"] is False


def test_get_daily_counts_fills_gaps():
    df = pd.DataFrame({"d": ["2024-01-01", "2024-01-01", "2024-01-04"]})
    series = get_daily_counts(df, "d")
    assert len(series) == 4, "missing days should be zero-filled"
    assert series.loc["2024-01-02"] == 0
    assert series.loc["2024-01-01"] == 2
