"""Tests for src/data_processing.py - loading, validation, and cleaning."""

import pandas as pd
import pytest

from data_processing import (
    load_data,
    validate_data,
    clean_data,
    detect_date_columns,
    get_string_columns,
)

from conftest import FakeUpload, SAMPLE_PATH


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def test_load_csv_upload(sample_raw):
    with open(SAMPLE_PATH, "rb") as f:
        df = load_data(FakeUpload(f.read(), "healthcare_sample.csv"))
    assert len(df) == len(sample_raw)
    assert list(df.columns) == list(sample_raw.columns)


def test_load_unsupported_format_raises():
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_data(FakeUpload(b"whatever", "data.txt"))


def test_load_header_only_csv_raises():
    with pytest.raises(ValueError):
        load_data(FakeUpload(b"patient_id,age\n", "empty.csv"))


def test_load_none_raises():
    with pytest.raises(ValueError):
        load_data(None)


def test_load_corrupt_excel_raises():
    with pytest.raises(ValueError, match="Error loading file"):
        load_data(FakeUpload(b"not an excel file", "bad.xlsx"))


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def test_validate_reports_imperfections(sample_raw):
    report = validate_data(sample_raw)
    assert report["is_valid"]
    assert report["total_rows"] == len(sample_raw)
    assert report["duplicate_rows"] > 0, "sample contains planted duplicates"
    assert sum(report["missing_values"].values()) > 0, "sample contains planted missing cells"


def test_validate_empty_dataframe():
    report = validate_data(pd.DataFrame())
    assert report["is_valid"] is False


# --------------------------------------------------------------------------
# Date detection
# --------------------------------------------------------------------------

def test_detect_mixed_date_formats():
    df = pd.DataFrame({
        "admission_date": ["2024-01-15", "15 Mar 2024", "2024-05-02", "not a date"],
        "note": ["a", "b", "c", "d"],
    })
    assert detect_date_columns(df) == ["admission_date"]


def test_detect_dates_ignores_plain_text():
    df = pd.DataFrame({
        "comment": ["patient improved", "follow up in 2 weeks", "discharged home"],
    })
    assert detect_date_columns(df) == []


def test_detect_dates_accepts_datetime_dtype(sample_clean):
    date_cols = detect_date_columns(sample_clean)
    assert "admission_date" in date_cols
    assert "discharge_date" in date_cols


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

def test_clean_removes_duplicates_and_empty_rows():
    df = pd.DataFrame({
        "patient_id": ["A", "A", None, "B"],
        "age": [30, 30, None, 45],
    })
    df_clean, report = clean_data(df)
    assert len(df_clean) == 2
    assert report["rows_removed"] == 2


def test_clean_normalizes_column_names():
    df = pd.DataFrame({"Patient ID": [1], "  Age ": [2], "Cost (PKR)": [3]})
    df_clean, _ = clean_data(df)
    assert list(df_clean.columns) == ["patient_id", "age", "cost_pkr"]


def test_clean_resolves_column_name_collisions():
    df = pd.DataFrame({"Age": [1], "age": [2], "AGE": [3]})
    df_clean, _ = clean_data(df)
    assert len(df_clean.columns) == len(set(df_clean.columns)) == 3


def test_clean_converts_dates(sample_raw):
    df_clean, _ = clean_data(sample_raw)
    assert pd.api.types.is_datetime64_any_dtype(df_clean["admission_date"])
    assert pd.api.types.is_datetime64_any_dtype(df_clean["discharge_date"])


def test_clean_handles_fully_empty_frame():
    df = pd.DataFrame(columns=["a", "b"])
    df_clean, _ = clean_data(df)
    assert df_clean.empty


# --------------------------------------------------------------------------
# String column detection (pandas 2.x object / pandas 3.x StringDtype)
# --------------------------------------------------------------------------

def test_get_string_columns(sample_clean):
    cols = get_string_columns(sample_clean)
    assert "patient_id" in cols
    assert "department" in cols
    assert "age" not in cols
