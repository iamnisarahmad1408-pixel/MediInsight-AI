"""
MediInsight AI - Forecasting Module

Operational demand forecasting for hospital admissions using scikit-learn.

Approach:
- Aggregate admissions to a continuous daily time series (missing days = 0)
- Engineer calendar features: day-of-week, month, weekend flag, linear trend
- Train a Ridge regression (chosen because it extrapolates the growth trend,
  unlike tree-based models which cannot extrapolate)
- Validate honestly on a held-out tail of the history (MAE / RMSE / MAPE)
- Refit on the full history and forecast the requested horizon
- Prediction intervals from out-of-sample residual quantiles
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

MODEL_DESCRIPTION = "Ridge regression (day-of-week + monthly seasonality + trend)"

MIN_HISTORY_DAYS = 90
MIN_RECORDS = 60
MAX_HORIZON = 365
HISTORY_RETURN_DAYS = 180


def get_daily_counts(df: pd.DataFrame, date_column: str) -> pd.Series:
    """
    Return daily record counts over a continuous date range.

    Days with no admissions are filled with 0 so that calendar
    features and rolling statistics behave correctly.

    Args:
        df: Input dataframe
        date_column: Column containing admission dates

    Returns:
        pd.Series: Counts indexed by day, or None if no valid dates
    """
    dates = pd.to_datetime(df[date_column], errors="coerce").dropna()
    if dates.empty:
        return None
    dates = dates.dt.normalize()
    counts = dates.value_counts().sort_index()
    full_index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    return counts.reindex(full_index, fill_value=0)


def _build_features(index: pd.DatetimeIndex, start_date: pd.Timestamp,
                    trend_scale: float, columns=None) -> pd.DataFrame:
    """Build the calendar feature frame for the given dates."""
    offsets = np.asarray((index - start_date).days, dtype=float)
    dow = pd.Series(np.asarray(index.dayofweek), index=index)
    month = pd.Series(np.asarray(index.month), index=index)

    frame = pd.DataFrame({"trend": offsets / trend_scale}, index=index)
    frame = pd.concat([
        frame,
        pd.get_dummies(dow, prefix="dow", dtype=float),
        pd.get_dummies(month, prefix="m", dtype=float),
    ], axis=1)
    frame["weekend"] = (dow >= 5).astype(float)

    if columns is not None:
        frame = frame.reindex(columns=columns, fill_value=0.0)
    return frame


def _fit_predict(train_index, train_values, target_index,
                 start_date, trend_scale, columns):
    """Train a scaled Ridge model on the training days and predict the target days."""
    X_train = _build_features(train_index, start_date, trend_scale, columns)
    X_target = _build_features(target_index, start_date, trend_scale, columns)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, train_values)
    return model.predict(scaler.transform(X_target.values))


def generate_forecast(df: pd.DataFrame, date_column: str, horizon: int = 30) -> dict:
    """
    Forecast daily admission volumes for the requested horizon.

    Args:
        df: Input dataframe
        date_column: Column containing admission dates
        horizon: Number of future days to project (1-365)

    Returns:
        dict: Forecast result with history, predictions, intervals,
              validation metrics, and period-over-period comparison
    """
    horizon = int(np.clip(horizon, 1, MAX_HORIZON))

    if date_column is None or date_column not in df.columns:
        return {"available": False, "reason": "No date column available for forecasting."}

    series = get_daily_counts(df, date_column)
    if series is None:
        return {"available": False, "reason": "No valid dates found in the date column."}
    if len(series) < MIN_HISTORY_DAYS:
        return {"available": False,
                "reason": f"At least {MIN_HISTORY_DAYS} days of history are required (found {len(series)})."}
    if series.sum() < MIN_RECORDS:
        return {"available": False, "reason": "Too few records to train a meaningful forecast."}
    if series.nunique() <= 1:
        return {"available": False, "reason": "Daily counts are constant; there is no pattern to learn."}

    start_date = series.index[0]
    trend_scale = max(1.0, float(len(series) - 1))

    # Canonical feature columns (future months missing from training become 0)
    columns = list(_build_features(series.index, start_date, trend_scale).columns)

    # Honest validation: train on the earlier portion, evaluate on the held-out tail
    n_holdout = int(min(90, max(28, len(series) // 5)))
    train_y = series.iloc[:-n_holdout]
    holdout_y = series.iloc[-n_holdout:]

    holdout_pred = _fit_predict(train_y.index, train_y.values, holdout_y.index,
                                start_date, trend_scale, columns)
    residuals = holdout_y.values - holdout_pred

    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    nonzero = holdout_y.values > 0
    mape = (float(np.mean(np.abs(residuals[nonzero] / holdout_y.values[nonzero])) * 100)
            if nonzero.any() else None)

    # Refit on the full history for the final forecast
    future_index = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                                 periods=horizon, freq="D")
    future_pred = _fit_predict(series.index, series.values, future_index,
                               start_date, trend_scale, columns)

    # Prediction intervals from out-of-sample residual quantiles
    q05, q95 = np.quantile(residuals, [0.05, 0.95])
    lower = np.maximum(0.0, future_pred + q05)
    upper = np.maximum(lower, future_pred + q95)

    previous_total = int(series.iloc[-horizon:].sum())
    next_total = float(future_pred.sum())
    change_percent = ((next_total - previous_total) / previous_total * 100
                      if previous_total > 0 else None)

    return {
        "available": True,
        "model": MODEL_DESCRIPTION,
        "horizon": horizon,
        "history": {
            "dates": list(series.index[-HISTORY_RETURN_DAYS:]),
            "counts": [int(v) for v in series.values[-HISTORY_RETURN_DAYS:]],
        },
        "forecast": {
            "dates": list(future_index),
            "predicted": [round(float(v), 2) for v in future_pred],
            "lower": [round(float(v), 2) for v in lower],
            "upper": [round(float(v), 2) for v in upper],
        },
        "metrics": {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape": round(mape, 1) if mape is not None else None,
            "validation_days": n_holdout,
        },
        "next_period_total": round(next_total, 1),
        "previous_period_total": previous_total,
        "change_percent": round(change_percent, 1) if change_percent is not None else None,
    }
