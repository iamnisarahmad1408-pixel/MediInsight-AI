"""End-to-end tests of the Streamlit app using streamlit.testing.AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def app_with_sample():
    at = AppTest.from_file(APP_PATH, default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    at.checkbox[0].check()  # "Use sample dataset"
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders_seven_tabs(app_with_sample):
    assert len(app_with_sample.tabs) == 7


def test_app_overview_metrics_render(app_with_sample):
    labels = [m.label for m in app_with_sample.metric]
    assert "Total Records" in labels
    assert "Readmission Rate" in labels, "hidden KPIs should now be surfaced"
    assert "Busiest Department" in labels


def test_app_forecast_metrics_render(app_with_sample):
    labels = [m.label for m in app_with_sample.metric]
    assert any("Projected next" in label for label in labels)
    assert "Validation error (MAE)" in labels


def test_app_anomaly_metrics_render(app_with_sample):
    labels = [m.label for m in app_with_sample.metric]
    assert "Total findings" in labels
    assert "Rule violations" in labels


def test_app_generates_executive_summary(app_with_sample):
    at = app_with_sample
    at.button[0].click().run()  # "Generate Executive Summary"
    assert not at.exception, at.exception
    bullets = [m.value for m in at.markdown
               if isinstance(m.value, str)
               and m.value.startswith("- ") and len(m.value) > 40]
    assert len(bullets) >= 5, "executive summary bullets did not render"


def test_app_answers_questions(app_with_sample):
    at = app_with_sample
    at.text_input[0].set_value("What is the readmission rate?")
    at.button[1].click().run()  # "Ask"
    assert not at.exception, at.exception
    answers = [m.value for m in at.markdown
               if isinstance(m.value, str) and m.value.startswith("**A:**")]
    assert answers, "Q&A answer did not render"
    assert "%" in answers[0]


def test_app_no_api_key_runs_offline(app_with_sample):
    """Without LLM_API_KEY the app must still work in offline mode."""
    notices = [m.value for m in app_with_sample.info
               if isinstance(m.value, str) and "offline mode" in m.value.lower()]
    assert notices, "offline mode notice should be visible in st.info"
