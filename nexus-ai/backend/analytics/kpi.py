"""
NEXUS AI — KPI Computation Engine
Auto-detects numeric columns and computes business-relevant KPIs.
Supports month-over-month change detection when date columns are present.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


def compute_kpis(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Compute key performance indicators from a DataFrame.

    Auto-detects numeric columns and calculates:
    - Total, mean, max, min for each numeric column
    - Month-over-month percentage change if a date column exists

    Args:
        df: Input DataFrame.

    Returns:
        List of KPI dictionaries with label, value, delta, trend, and unit.
    """
    kpis: List[Dict[str, Any]] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        logger.warning("No numeric columns found for KPI computation")
        return kpis

    date_col = _detect_date_column(df)

    for col in numeric_cols[:8]:  # Cap at 8 columns to keep it manageable
        series = df[col].dropna()
        if len(series) == 0:
            continue

        total = float(series.sum())
        mean = float(series.mean())
        max_val = float(series.max())
        min_val = float(series.min())

        # Month-over-month delta
        delta, trend = _compute_mom_change(df, col, date_col)

        # Total KPI
        kpis.append({
            "label": f"Total {col}",
            "value": round(total, 2),
            "delta": delta,
            "trend": trend,
            "unit": _infer_unit(col),
        })

        # Average KPI
        kpis.append({
            "label": f"Avg {col}",
            "value": round(mean, 2),
            "delta": None,
            "trend": None,
            "unit": _infer_unit(col),
        })

        # Max KPI
        kpis.append({
            "label": f"Max {col}",
            "value": round(max_val, 2),
            "delta": None,
            "trend": None,
            "unit": _infer_unit(col),
        })

        # Min KPI
        kpis.append({
            "label": f"Min {col}",
            "value": round(min_val, 2),
            "delta": None,
            "trend": None,
            "unit": _infer_unit(col),
        })

    # Add row count KPI
    kpis.insert(0, {
        "label": "Total Records",
        "value": len(df),
        "delta": None,
        "trend": None,
        "unit": "rows",
    })

    logger.info(f"Computed {len(kpis)} KPIs across {len(numeric_cols)} numeric columns")
    return kpis


def _compute_mom_change(
    df: pd.DataFrame,
    column: str,
    date_col: Optional[str],
) -> tuple:
    """
    Compute month-over-month percentage change if a date column is available.

    Returns:
        Tuple of (delta_percentage, trend_direction).
    """
    if date_col is None:
        return None, None

    try:
        temp = df[[date_col, column]].dropna().copy()
        temp[date_col] = pd.to_datetime(temp[date_col])
        temp = temp.sort_values(date_col)
        temp["month"] = temp[date_col].dt.to_period("M")

        monthly = temp.groupby("month")[column].sum()
        if len(monthly) < 2:
            return None, None

        current = float(monthly.iloc[-1])
        previous = float(monthly.iloc[-2])

        if previous == 0:
            return None, None

        delta = round(((current - previous) / previous) * 100, 2)
        trend = "up" if delta > 0 else ("down" if delta < 0 else "flat")
        return delta, trend

    except Exception as exc:
        logger.debug(f"MoM calculation failed for {column}: {exc}")
        return None, None


def _detect_date_column(df: pd.DataFrame) -> Optional[str]:
    """Detect a date column in the DataFrame."""
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns
    if len(datetime_cols) > 0:
        return datetime_cols[0]

    date_keywords = ["date", "time", "timestamp", "created", "updated"]
    for col in df.columns:
        if any(kw in col.lower() for kw in date_keywords):
            try:
                pd.to_datetime(df[col].dropna().head(5))
                return col
            except (ValueError, TypeError):
                continue
    return None


def _infer_unit(column_name: str) -> Optional[str]:
    """Infer unit from column name heuristics."""
    name = column_name.lower()
    if any(kw in name for kw in ["price", "cost", "revenue", "amount", "salary", "total"]):
        return "$"
    if any(kw in name for kw in ["pct", "percent", "rate", "ratio"]):
        return "%"
    if any(kw in name for kw in ["count", "qty", "quantity", "num", "number"]):
        return "count"
    if any(kw in name for kw in ["weight", "mass"]):
        return "kg"
    if any(kw in name for kw in ["temp", "temperature"]):
        return "°C"
    return None
