"""Shared pytest fixtures for the MediInsight AI test suite."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_data" / "healthcare_sample.csv"


class FakeUpload:
    """Minimal stand-in for a Streamlit UploadedFile (file-like with .name)."""

    def __init__(self, payload: bytes, name: str):
        import io
        self._buffer = io.BytesIO(payload)
        self.name = name

    def read(self, *args):
        return self._buffer.read(*args)

    def seek(self, *args):
        return self._buffer.seek(*args)

    def tell(self):
        return self._buffer.tell()


@pytest.fixture(scope="session")
def sample_raw() -> pd.DataFrame:
    """The synthetic sample dataset exactly as a user would upload it."""
    return pd.read_csv(SAMPLE_PATH)


@pytest.fixture(scope="session")
def sample_clean(sample_raw):
    """The sample dataset after the cleaning pipeline."""
    from data_processing import clean_data
    df_clean, _ = clean_data(sample_raw)
    return df_clean


@pytest.fixture(scope="session")
def healthcare_cols(sample_clean):
    """Detected semantic column roles for the cleaned sample."""
    from analytics import identify_healthcare_columns
    return identify_healthcare_columns(sample_clean)


@pytest.fixture(scope="session")
def kpis(sample_clean):
    """KPIs computed from the cleaned sample."""
    from analytics import calculate_basic_kpis
    return calculate_basic_kpis(sample_clean)


@pytest.fixture(scope="session")
def forecast(sample_clean, healthcare_cols):
    """A 30-day forecast for the cleaned sample."""
    from prediction import generate_forecast
    return generate_forecast(sample_clean, healthcare_cols["admission_date"], horizon=30)


@pytest.fixture(scope="session")
def anomalies(sample_clean, healthcare_cols):
    """Full anomaly analysis for the cleaned sample."""
    from anomaly_detection import run_anomaly_analysis
    return run_anomaly_analysis(sample_clean, healthcare_cols)
