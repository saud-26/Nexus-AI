"""
NEXUS AI — Forecasting Engine
Time-series forecasting using scikit-learn LinearRegression and statsmodels ARIMA.
Optimized for lightweight execution on 16GB RAM systems.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


def forecast_linear(
    df: pd.DataFrame,
    column: str,
    periods: int = 12,
) -> Dict[str, Any]:
    """
    Forecast future values using scikit-learn LinearRegression.

    Args:
        df: Input DataFrame with the target column.
        column: Name of the numeric column to forecast.
        periods: Number of future periods to predict.

    Returns:
        Dictionary containing dates/indices, predictions, and confidence intervals.
    """
    from sklearn.linear_model import LinearRegression

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found")

    series = df[column].dropna().reset_index(drop=True)
    if len(series) < 3:
        raise ValueError("Need at least 3 data points for forecasting")

    x_train = np.arange(len(series)).reshape(-1, 1)
    y_train = series.values.astype(float)

    model = LinearRegression()
    model.fit(x_train, y_train)

    # Predict future periods
    x_future = np.arange(len(series), len(series) + periods).reshape(-1, 1)
    predictions = model.predict(x_future).tolist()

    # Compute residual standard error for confidence interval
    y_pred_train = model.predict(x_train)
    residuals = y_train - y_pred_train
    std_err = float(np.std(residuals))

    confidence_upper = [p + 1.96 * std_err for p in predictions]
    confidence_lower = [p - 1.96 * std_err for p in predictions]

    # Try to generate date indices if a date column exists
    date_col = _detect_date_column(df)
    if date_col:
        last_date = pd.to_datetime(df[date_col].dropna().iloc[-1])
        future_dates = pd.date_range(start=last_date, periods=periods + 1, freq="D")[1:]
        indices = [d.isoformat() for d in future_dates]
    else:
        indices = list(range(len(series), len(series) + periods))

    logger.info(f"Linear forecast: {column} → {periods} periods (R²={model.score(x_train, y_train):.3f})")

    return {
        "method": "linear_regression",
        "column": column,
        "periods": periods,
        "indices": indices,
        "predictions": [round(p, 4) for p in predictions],
        "confidence_upper": [round(p, 4) for p in confidence_upper],
        "confidence_lower": [round(p, 4) for p in confidence_lower],
        "r_squared": round(float(model.score(x_train, y_train)), 4),
        "slope": round(float(model.coef_[0]), 4),
        "intercept": round(float(model.intercept_), 4),
    }


def forecast_arima(
    df: pd.DataFrame,
    column: str,
    periods: int = 12,
    order: tuple = (1, 1, 1),
) -> Dict[str, Any]:
    """
    Forecast future values using statsmodels ARIMA.

    Args:
        df: Input DataFrame with the target column.
        column: Name of the numeric column to forecast.
        periods: Number of future periods to predict.
        order: ARIMA (p, d, q) order tuple.

    Returns:
        Dictionary containing dates/indices, predictions, and confidence intervals.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        logger.warning("statsmodels not available, falling back to linear")
        return forecast_linear(df, column, periods)

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found")

    series = df[column].dropna().reset_index(drop=True).astype(float)
    if len(series) < 10:
        logger.warning("Insufficient data for ARIMA, falling back to linear")
        return forecast_linear(df, column, periods)

    try:
        model = ARIMA(series, order=order)
        fitted = model.fit()

        forecast_result = fitted.get_forecast(steps=periods)
        predictions = forecast_result.predicted_mean.tolist()
        conf_int = forecast_result.conf_int()

        confidence_lower = conf_int.iloc[:, 0].tolist()
        confidence_upper = conf_int.iloc[:, 1].tolist()

        # Date indices
        date_col = _detect_date_column(df)
        if date_col:
            last_date = pd.to_datetime(df[date_col].dropna().iloc[-1])
            future_dates = pd.date_range(start=last_date, periods=periods + 1, freq="D")[1:]
            indices = [d.isoformat() for d in future_dates]
        else:
            indices = list(range(len(series), len(series) + periods))

        logger.info(f"ARIMA forecast: {column} → {periods} periods (AIC={fitted.aic:.1f})")

        return {
            "method": "arima",
            "column": column,
            "periods": periods,
            "order": list(order),
            "indices": indices,
            "predictions": [round(p, 4) for p in predictions],
            "confidence_upper": [round(p, 4) for p in confidence_upper],
            "confidence_lower": [round(p, 4) for p in confidence_lower],
            "aic": round(float(fitted.aic), 2),
            "bic": round(float(fitted.bic), 2),
        }

    except Exception as exc:
        logger.warning(f"ARIMA failed ({exc}), falling back to linear")
        return forecast_linear(df, column, periods)


def _detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """
    Attempt to detect a date/datetime column in the DataFrame.

    Returns:
        Column name if found, None otherwise.
    """
    # Check existing datetime columns
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(datetime_cols) > 0:
        return datetime_cols[0]

    # Try to parse common date column names
    date_keywords = ["date", "time", "timestamp", "created", "updated", "day", "month"]
    for col in df.columns:
        if any(kw in col.lower() for kw in date_keywords):
            try:
                pd.to_datetime(df[col].dropna().head(5))
                return col
            except (ValueError, TypeError):
                continue

    return None
