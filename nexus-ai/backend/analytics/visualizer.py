"""
NEXUS AI — Chart Visualizer
Plotly chart generation engine with a consistent dark neon theme.
All functions return Plotly figure JSON for serialization and frontend rendering.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from loguru import logger

# ── Theme Constants ───────────────────────────────────────────────────

BG_COLOR = "#0a0a0a"
PAPER_COLOR = "#0a0a0a"
ACCENT_COLOR = "#00d4ff"
GRID_COLOR = "rgba(0,212,255,0.08)"
TEXT_COLOR = "#e0e0e0"
FONT_FAMILY = "Inter, system-ui, sans-serif"

COLOR_PALETTE = [
    "#00d4ff", "#7c3aed", "#f43f5e", "#10b981",
    "#f59e0b", "#6366f1", "#ec4899", "#14b8a6",
    "#8b5cf6", "#ef4444",
]


def _apply_dark_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply the Nexus dark neon theme to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=PAPER_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(family=FONT_FAMILY, color=TEXT_COLOR, size=12),
        title=dict(
            text=title,
            font=dict(size=18, color=ACCENT_COLOR),
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(
            bgcolor="rgba(0,0,0,0.5)",
            bordercolor="rgba(0,212,255,0.2)",
            borderwidth=1,
        ),
        margin=dict(l=50, r=30, t=60, b=40),
        hoverlabel=dict(
            bgcolor="rgba(10,10,10,0.9)",
            bordercolor=ACCENT_COLOR,
            font=dict(color=TEXT_COLOR),
        ),
    )
    return fig


def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "Line Chart",
    color: Optional[str] = None,
) -> str:
    """
    Generate a line chart.

    Args:
        df: Input DataFrame.
        x: Column name for X axis.
        y: Column name for Y axis.
        title: Chart title.
        color: Optional column for color grouping.

    Returns:
        Plotly figure as JSON string.
    """
    fig = px.line(
        df, x=x, y=y, color=color,
        color_discrete_sequence=COLOR_PALETTE,
    )
    fig.update_traces(line=dict(width=2))
    _apply_dark_theme(fig, title)
    logger.debug(f"Generated line chart: {title}")
    return fig.to_json()


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "Bar Chart",
    color: Optional[str] = None,
    orientation: str = "v",
) -> str:
    """
    Generate a bar chart.

    Args:
        df: Input DataFrame.
        x: Column name for X axis.
        y: Column name for Y axis.
        title: Chart title.
        color: Optional column for color grouping.
        orientation: 'v' for vertical, 'h' for horizontal.

    Returns:
        Plotly figure as JSON string.
    """
    fig = px.bar(
        df, x=x, y=y, color=color,
        orientation=orientation,
        color_discrete_sequence=COLOR_PALETTE,
    )
    fig.update_traces(marker_line_width=0, opacity=0.85)
    _apply_dark_theme(fig, title)
    logger.debug(f"Generated bar chart: {title}")
    return fig.to_json()


def correlation_heatmap(
    df: pd.DataFrame,
    title: str = "Correlation Heatmap",
) -> str:
    """
    Generate a correlation heatmap for numeric columns.

    Args:
        df: Input DataFrame.
        title: Chart title.

    Returns:
        Plotly figure as JSON string.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        logger.warning("Not enough numeric columns for correlation heatmap")
        return "{}"

    corr = numeric_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[
            [0, "#1e1b4b"],
            [0.25, "#4c1d95"],
            [0.5, "#0a0a0a"],
            [0.75, "#0e7490"],
            [1, "#00d4ff"],
        ],
        zmin=-1,
        zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=10, color=TEXT_COLOR),
        hoverongaps=False,
    ))
    _apply_dark_theme(fig, title)
    fig.update_layout(
        xaxis=dict(tickangle=45),
        height=500,
    )
    logger.debug(f"Generated correlation heatmap: {title}")
    return fig.to_json()


def histogram(
    df: pd.DataFrame,
    column: str,
    title: str = "Distribution",
    nbins: int = 30,
) -> str:
    """
    Generate a histogram for a single column.

    Args:
        df: Input DataFrame.
        column: Column name to plot.
        title: Chart title.
        nbins: Number of histogram bins.

    Returns:
        Plotly figure as JSON string.
    """
    fig = px.histogram(
        df, x=column, nbins=nbins,
        color_discrete_sequence=[ACCENT_COLOR],
    )
    fig.update_traces(marker_line_width=0, opacity=0.75)
    _apply_dark_theme(fig, f"{title} — {column}")
    logger.debug(f"Generated histogram: {column}")
    return fig.to_json()


def scatter(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "Scatter Plot",
    color: Optional[str] = None,
    size: Optional[str] = None,
) -> str:
    """
    Generate a scatter plot.

    Args:
        df: Input DataFrame.
        x: Column name for X axis.
        y: Column name for Y axis.
        title: Chart title.
        color: Optional column for color encoding.
        size: Optional column for size encoding.

    Returns:
        Plotly figure as JSON string.
    """
    fig = px.scatter(
        df, x=x, y=y, color=color, size=size,
        color_discrete_sequence=COLOR_PALETTE,
    )
    fig.update_traces(marker=dict(line=dict(width=0)))
    _apply_dark_theme(fig, title)
    logger.debug(f"Generated scatter: {x} vs {y}")
    return fig.to_json()


def forecast_chart(
    historical: pd.DataFrame,
    x_col: str,
    y_col: str,
    forecast_indices: list,
    predictions: list,
    upper: list,
    lower: list,
    title: str = "Forecast",
) -> str:
    """
    Generate a forecast chart with historical data, predictions, and confidence bands.

    Args:
        historical: Historical data DataFrame.
        x_col: X axis column name.
        y_col: Y axis column name.
        forecast_indices: Future period indices.
        predictions: Predicted values.
        upper: Upper confidence bound.
        lower: Lower confidence bound.
        title: Chart title.

    Returns:
        Plotly figure as JSON string.
    """
    fig = go.Figure()

    # Historical line
    fig.add_trace(go.Scatter(
        x=historical[x_col] if x_col in historical.columns else list(range(len(historical))),
        y=historical[y_col],
        mode="lines",
        name="Historical",
        line=dict(color=ACCENT_COLOR, width=2),
    ))

    # Predictions line
    fig.add_trace(go.Scatter(
        x=forecast_indices,
        y=predictions,
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#f59e0b", width=2, dash="dash"),
        marker=dict(size=6),
    ))

    # Confidence band
    fig.add_trace(go.Scatter(
        x=forecast_indices + forecast_indices[::-1],
        y=upper + lower[::-1],
        fill="toself",
        fillcolor="rgba(245,158,11,0.1)",
        line=dict(color="rgba(245,158,11,0)"),
        name="95% Confidence",
        showlegend=True,
    ))

    _apply_dark_theme(fig, title)
    logger.debug(f"Generated forecast chart: {title}")
    return fig.to_json()
