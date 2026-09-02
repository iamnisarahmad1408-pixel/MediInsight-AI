"""Tests for src/analytics.py - KPIs and column-role detection."""

import numpy as np
import pandas as pd

from analytics import calculate_basic_kpis, identify_healthcare_columns


def test_identify_all_roles(healthcare_cols):
    expected = {"patient_id", "department", "admission_date", "discharge_date",
                "diagnosis", "age", "gender", "readmission", "cost", "length_of_stay"}
    assert expected <= set(healthcare_cols)


def test_identify_roles_with_messy_names():
    df = pd.DataFrame(columns=["Patient ID", "Admit Date", "Total Cost"])
    roles = identify_healthcare_columns(df)
    assert roles.get("patient_id") == "Patient ID"
    assert roles.get("admission_date") == "Admit Date"
    assert roles.get("cost") == "Total Cost"


def test_kpis_grounded_in_sample(kpis, sample_clean):
    assert kpis["total_records"] == len(sample_clean)
    assert kpis["unique_patients"] == sample_clean["patient_id"].nunique()
    assert 0 < kpis["readmission_rate_percent"] < 100


def test_kpis_never_contain_nan_on_garbage_dates():
    """Unparseable dates must not leak NaN into KPI values."""
    df = pd.DataFrame({
        "patient_id": ["A", "B"],
        "admission_date": ["garbage", "nonsense"],
        "discharge_date": ["junk", "rubbish"],
        "age": [50, None],
    })
    kpis = calculate_basic_kpis(df)
    for key, value in kpis.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            assert not pd.isna(value), f"KPI '{key}' is NaN"


def test_kpis_empty_dataframe():
    kpis = calculate_basic_kpis(pd.DataFrame())
    assert kpis == {"total_records": 0}


def test_kpis_stay_finite_with_outliers():
    """Outlier values remain in the data, but KPIs stay finite and correct."""
    df = pd.DataFrame({
        "patient_id": ["A", "B", "C"],
        "admission_date": ["2024-01-01", "2024-02-01", "2024-03-01"],
        "discharge_date": ["2024-01-05", "2024-02-09", "2024-03-10"],
        "age": [40, 50, 200],
    })
    kpis = calculate_basic_kpis(df)
    assert kpis["average_age"] == 96.67
    assert kpis["average_length_of_stay"] == 7.0
