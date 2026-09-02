"""
MediInsight AI - Anomaly Detection Module

Three complementary layers of anomaly screening:

1. Plausibility rules - deterministic checks for clinically impossible
   values (negative ages, discharges before admissions, extreme costs)
2. Daily volume anomalies - rolling z-scores on the admissions time series
   to find statistically unusual days (surges or drops)
3. Record-level outliers - unsupervised Isolation Forest over the numeric
   features, with per-record explanations based on feature z-scores
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from prediction import get_daily_counts

AGE_MIN, AGE_MAX = 0, 120
LOS_MAX_DAYS = 365
COST_Z_THRESHOLD = 5.0
VOLUME_WINDOW = 28
VOLUME_Z_THRESHOLD = 2.5
DEFAULT_CONTAMINATION = 0.02
MIN_RECORDS_FOR_ISOLATION_FOREST = 50
MAX_EXAMPLES = 20
EXPLANATION_Z_THRESHOLD = 2.5


def _as_number(value):
    """Convert numpy scalars to clean native numbers for reporting."""
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return int(number) if number.is_integer() else round(number, 2)


def detect_rule_violations(df: pd.DataFrame, healthcare_cols: dict) -> dict:
    """
    Check for clinically implausible values using deterministic rules.

    Args:
        df: Input dataframe
        healthcare_cols: Mapping of semantic roles to column names

    Returns:
        dict: {"total": int, "rules": [{"key", "description", "count", "examples"}]}
    """
    rules = []

    def add_rule(key, description, values, mask):
        mask = mask.fillna(False) if hasattr(mask, "fillna") else mask
        flagged = values[mask]
        flagged = flagged.dropna()
        if flagged.empty:
            return
        rules.append({
            "key": key,
            "description": description,
            "count": int(len(flagged)),
            "examples": [
                {"row": int(idx), "value": _as_number(val)}
                for idx, val in flagged.head(3).items()
            ],
        })

    # Age outside the plausible human range
    if "age" in healthcare_cols:
        age = pd.to_numeric(df[healthcare_cols["age"]], errors="coerce")
        add_rule("age_implausible",
                 f"Age outside the plausible range ({AGE_MIN}-{AGE_MAX} years)",
                 age, (age < AGE_MIN) | (age > AGE_MAX))

    # Discharge earlier than admission (also yields stay length)
    stay_values = None
    if "admission_date" in healthcare_cols and "discharge_date" in healthcare_cols:
        admission = pd.to_datetime(df[healthcare_cols["admission_date"]], errors="coerce")
        discharge = pd.to_datetime(df[healthcare_cols["discharge_date"]], errors="coerce")
        stay_values = (discharge - admission).dt.days
        add_rule("discharge_before_admission",
                 "Discharge date earlier than admission date",
                 stay_values, stay_values < 0)

    # Length of stay outside a plausible range
    if "length_of_stay" in healthcare_cols:
        stay = pd.to_numeric(df[healthcare_cols["length_of_stay"]], errors="coerce")
    else:
        stay = stay_values
    if stay is not None:
        add_rule("los_implausible",
                 f"Length of stay outside 0-{LOS_MAX_DAYS} days",
                 stay, (stay < 0) | (stay > LOS_MAX_DAYS))

    # Cost problems: non-positive values and statistical extremes
    if "cost" in healthcare_cols:
        cost = pd.to_numeric(df[healthcare_cols["cost"]], errors="coerce")
        add_rule("cost_non_positive", "Non-positive treatment cost",
                 cost, cost <= 0)
        std = cost.std()
        if std is not None and np.isfinite(std) and std > 0:
            z = (cost - cost.mean()) / std
            add_rule("cost_extreme",
                     f"Treatment cost more than {COST_Z_THRESHOLD:.0f} standard deviations above average",
                     cost, z > COST_Z_THRESHOLD)

    return {"total": int(sum(r["count"] for r in rules)), "rules": rules}


def detect_daily_volume_anomalies(df: pd.DataFrame, date_column,
                                  window: int = VOLUME_WINDOW,
                                  threshold: float = VOLUME_Z_THRESHOLD) -> dict:
    """
    Find days whose admission volume deviates strongly from the rolling norm.

    Args:
        df: Input dataframe
        date_column: Column containing admission dates
        window: Rolling window size in days
        threshold: Absolute z-score above which a day is flagged

    Returns:
        dict: {"available", "window", "threshold", "series", "flagged"}
    """
    result = {"available": False}
    if date_column is None or date_column not in df.columns:
        return result

    series = get_daily_counts(df, date_column)
    if series is None or len(series) < window + 7:
        return result

    rolling_mean = series.rolling(window, min_periods=max(7, window // 2)).mean()
    rolling_std = series.rolling(window, min_periods=max(7, window // 2)).std()
    z_scores = (series - rolling_mean) / rolling_std.replace(0.0, np.nan)

    flagged = z_scores.dropna()
    flagged = flagged[flagged.abs() >= threshold]

    return {
        "available": True,
        "window": window,
        "threshold": threshold,
        "series": {
            "dates": [ts.strftime("%Y-%m-%d") for ts in series.index],
            "counts": [int(v) for v in series.values],
        },
        "flagged": [
            {
                "date": ts.strftime("%Y-%m-%d"),
                "count": int(series.loc[ts]),
                "expected": round(float(rolling_mean.loc[ts]), 1),
                "z_score": round(float(z_scores.loc[ts]), 2),
            }
            for ts in flagged.index
        ],
    }


def detect_record_anomalies(df: pd.DataFrame, healthcare_cols: dict,
                            contamination: float = DEFAULT_CONTAMINATION,
                            random_state: int = 42) -> dict:
    """
    Flag the most unusual records using an Isolation Forest.

    Explanations report the features whose z-scores are furthest from
    the column mean; records with no individually extreme feature are
    reported as multivariate outliers.

    Args:
        df: Input dataframe
        healthcare_cols: Mapping of semantic roles to column names
        contamination: Expected share of anomalous records
        random_state: Seed for reproducibility

    Returns:
        dict: {"available", "contamination", "n_flagged", "columns_used", "anomalies"}
    """
    result = {"available": False}
    if len(df) < MIN_RECORDS_FOR_ISOLATION_FOREST:
        result["reason"] = (f"At least {MIN_RECORDS_FOR_ISOLATION_FOREST} records "
                            "are required for record-level outlier detection.")
        return result

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        result["reason"] = "At least 2 numeric columns are required."
        return result

    features = df[numeric_cols].copy()
    features = features.fillna(features.median()).astype(float)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features.values)

    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=random_state)
    labels = model.fit_predict(scaled)
    # Higher score = more anomalous (negated decision function)
    scores = -model.decision_function(scaled)

    means = features.mean()
    stds = features.std().replace(0.0, np.nan)

    id_column = healthcare_cols.get("patient_id")
    records = []
    for position in np.where(labels == -1)[0]:
        row = features.iloc[position]
        z_row = (row - means) / stds
        ordered = z_row.reindex(z_row.abs().sort_values(ascending=False).index)

        reasons = []
        for column, z_value in ordered.head(2).items():
            if np.isfinite(z_value) and abs(z_value) >= EXPLANATION_Z_THRESHOLD:
                reasons.append(f"{column}={_as_number(row[column])} (z={z_value:+.1f})")

        patient = ""
        if id_column and id_column in df.columns:
            patient_value = df.iloc[position][id_column]
            if pd.notna(patient_value):
                patient = str(patient_value)

        records.append({
            "row": int(df.index[position]),
            "patient": patient,
            "score": round(float(scores[position]), 3),
            "reasons": reasons or ["unusual combination of values (multivariate outlier)"],
        })

    records.sort(key=lambda r: r["score"], reverse=True)
    return {
        "available": True,
        "contamination": contamination,
        "n_flagged": len(records),
        "columns_used": numeric_cols,
        "anomalies": records[:MAX_EXAMPLES],
    }


def run_anomaly_analysis(df: pd.DataFrame, healthcare_cols: dict) -> dict:
    """
    Run all three anomaly screening layers.

    Args:
        df: Input dataframe
        healthcare_cols: Mapping of semantic roles to column names

    Returns:
        dict: {"rule_violations", "daily_volume", "record_anomalies", "summary"}
    """
    rule_violations = detect_rule_violations(df, healthcare_cols)
    daily_volume = detect_daily_volume_anomalies(df, healthcare_cols.get("admission_date"))
    record_anomalies = detect_record_anomalies(df, healthcare_cols)

    total = (rule_violations["total"]
             + len(daily_volume.get("flagged", []))
             + record_anomalies.get("n_flagged", 0))

    return {
        "rule_violations": rule_violations,
        "daily_volume": daily_volume,
        "record_anomalies": record_anomalies,
        "summary": {"total_flagged": total},
    }
