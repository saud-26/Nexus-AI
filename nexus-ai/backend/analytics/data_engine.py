"""
NEXUS AI — Data Engine
Core data loading and profiling engine using Pandas.
Handles CSV/Excel ingestion, statistical profiling, trend detection, and outlier analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


def load_file(path: str) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a Pandas DataFrame.

    Args:
        path: Absolute or relative path to the data file.

    Returns:
        Loaded DataFrame.

    Raises:
        ValueError: If file format is unsupported.
        FileNotFoundError: If file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = file_path.suffix.lower()
    logger.info(f"Loading data file: {file_path.name} ({suffix})")

    if suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8", on_bad_lines="warn")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use CSV or XLSX.")

    logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def profile(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a comprehensive statistical profile of the DataFrame.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary containing shape, dtypes, null counts, describe stats, and sample rows.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    describe = df.describe(include="all").fillna("").to_dict()

    null_counts = df.isnull().sum().to_dict()
    null_pct = (df.isnull().sum() / len(df) * 100).round(2).to_dict()

    return {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "null_counts": null_counts,
        "null_percentages": null_pct,
        "describe": describe,
        "sample_head": df.head(5).fillna("").to_dict(orient="records"),
        "sample_tail": df.tail(5).fillna("").to_dict(orient="records"),
        "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1_048_576, 2),
    }


def detect_trends(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    Detect linear trend in a numeric column using least-squares regression.

    Args:
        df: Input DataFrame.
        column: Name of the numeric column to analyze.

    Returns:
        Dictionary with slope, direction, strength (R²), and summary.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")

    series = df[column].dropna().reset_index(drop=True)
    if len(series) < 3:
        return {"slope": 0, "direction": "flat", "strength": 0, "summary": "Insufficient data"}

    x = np.arange(len(series))
    y = series.values.astype(float)

    # Linear regression
    coeffs = np.polyfit(x, y, 1)
    slope = float(coeffs[0])

    # R² calculation
    y_pred = np.polyval(coeffs, x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

    direction = "up" if slope > 0.01 else ("down" if slope < -0.01 else "flat")
    strength_label = "strong" if abs(r_squared) > 0.7 else ("moderate" if abs(r_squared) > 0.4 else "weak")

    return {
        "slope": round(slope, 4),
        "direction": direction,
        "r_squared": round(r_squared, 4),
        "strength": strength_label,
        "summary": f"Column '{column}' shows a {strength_label} {direction}ward trend (slope={slope:.4f}, R²={r_squared:.4f})",
    }


def detect_anomalies(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    Detect outliers in a numeric column using the IQR method.

    Args:
        df: Input DataFrame.
        column: Name of the numeric column.

    Returns:
        Dictionary with outlier indices, count, bounds, and affected values.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")

    series = df[column].dropna()
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (series < lower_bound) | (series > upper_bound)
    outlier_indices = series[outlier_mask].index.tolist()
    outlier_values = series[outlier_mask].tolist()

    return {
        "column": column,
        "method": "IQR",
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outlier_count": len(outlier_indices),
        "outlier_indices": outlier_indices[:50],  # Cap at 50 for serialization
        "outlier_values": [round(v, 4) for v in outlier_values[:50]],
        "pct_outliers": round(len(outlier_indices) / len(series) * 100, 2) if len(series) > 0 else 0,
    }


def top_correlations(df: pd.DataFrame, n: int = 10) -> List[Dict[str, Any]]:
    """
    Find the top N most correlated numeric column pairs.

    Args:
        df: Input DataFrame.
        n: Number of top correlations to return.

    Returns:
        List of dicts with col1, col2, and correlation coefficient.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return []

    corr_matrix = numeric_df.corr()

    # Flatten upper triangle (exclude diagonal and duplicates)
    pairs: List[Dict[str, Any]] = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(corr_matrix.iloc[i, j])
            if not np.isnan(r):
                pairs.append({
                    "col1": cols[i],
                    "col2": cols[j],
                    "correlation": round(r, 4),
                    "strength": "strong" if abs(r) > 0.7 else ("moderate" if abs(r) > 0.4 else "weak"),
                })

    # Sort by absolute correlation descending
    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return pairs[:n]


def business_chart(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Build a simple business-friendly bar chart dataset from common sales columns.

    The frontend can render this without Plotly by grouping one categorical column
    against one numeric measure.
    """
    category_candidates = ["region", "category", "product", "sales_channel"]
    value_candidates = ["revenue", "sales", "amount", "units_sold", "quantity", "profit"]

    lower_to_original = {col.lower(): col for col in df.columns}
    category_col = next((lower_to_original[col] for col in category_candidates if col in lower_to_original), None)
    value_col = next((lower_to_original[col] for col in value_candidates if col in lower_to_original), None)

    if not category_col:
        object_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        category_col = object_cols[0] if object_cols else None
    if not value_col:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        value_col = numeric_cols[0] if numeric_cols else None
    if not category_col or not value_col:
        return {"type": "bar", "title": "No chartable category/value pair found", "data": []}

    chart_df = df[[category_col, value_col]].dropna()
    if chart_df.empty:
        return {"type": "bar", "title": "No complete values available for chart", "data": []}

    grouped = (
        chart_df.groupby(category_col, dropna=True)[value_col]
        .sum()
        .sort_values(ascending=False)
        .head(8)
    )

    return {
        "type": "bar",
        "title": f"{value_col} by {category_col}",
        "category": category_col,
        "value": value_col,
        "data": [
            {"label": str(label), "value": round(float(value), 2)}
            for label, value in grouped.items()
        ],
    }
