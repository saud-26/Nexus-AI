"""
NEXUS AI — Data Analyst Agent
Accepts CSV/Excel files, runs statistical analysis, and generates AI-powered insights.
Uses Pandas for computation and Ollama for natural language summaries.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import ollama as ollama_client
from loguru import logger

from backend.analytics.data_engine import (
    detect_anomalies,
    detect_trends,
    load_file,
    profile,
    top_correlations,
)
from backend.analytics.visualizer import (
    bar_chart,
    correlation_heatmap,
    histogram,
    line_chart,
)
from backend.config import get_settings

settings = get_settings()


def analyze_data(file_path: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Perform comprehensive data analysis on a CSV or Excel file.

    Pipeline:
    1. Load file into DataFrame
    2. Generate statistical profile (describe, dtypes, nulls)
    3. Compute correlation matrix
    4. Detect trends on all numeric columns
    5. Detect outliers using IQR method
    6. Generate Plotly charts
    7. Use Ollama to produce natural language insights and recommendations

    Args:
        file_path: Path to the CSV or Excel file.
        model: Ollama model to use (defaults to analysis model).

    Returns:
        Dict with stats, summary, insights, recommendations, and chart JSON.
    """
    model = model or settings.MODEL_ANALYSIS
    logger.info(f"Data Analyst Agent: analyzing {file_path} with {model}")

    # 1. Load
    df = load_file(file_path)

    # 2. Profile
    stats = profile(df)

    # 3. Correlations
    correlations = top_correlations(df)

    # 4. Trends
    trends = {}
    for col in stats["numeric_columns"][:5]:  # Top 5 numeric columns
        try:
            trends[col] = detect_trends(df, col)
        except Exception as exc:
            logger.debug(f"Trend detection skipped for {col}: {exc}")

    # 5. Anomalies
    anomalies = {}
    for col in stats["numeric_columns"][:5]:
        try:
            anomalies[col] = detect_anomalies(df, col)
        except Exception as exc:
            logger.debug(f"Anomaly detection skipped for {col}: {exc}")

    # 6. Charts
    charts: List[Dict[str, Any]] = []
    numeric_cols = stats["numeric_columns"]

    if len(numeric_cols) >= 2:
        try:
            charts.append({
                "type": "correlation_heatmap",
                "json": correlation_heatmap(df, "Correlation Matrix"),
            })
        except Exception:
            pass

    for col in numeric_cols[:3]:
        try:
            charts.append({
                "type": "histogram",
                "column": col,
                "json": histogram(df, col, f"Distribution of {col}"),
            })
        except Exception:
            pass

    if len(numeric_cols) >= 2:
        try:
            charts.append({
                "type": "line",
                "json": line_chart(df.head(100), numeric_cols[0], numeric_cols[1],
                                   f"{numeric_cols[0]} vs {numeric_cols[1]}"),
            })
        except Exception:
            pass

    # 7. AI Insights
    summary, insights, recommendations = _generate_ai_insights(stats, correlations, trends, anomalies, model)

    result = {
        "file_path": file_path,
        "stats": stats,
        "correlations": correlations,
        "trends": trends,
        "anomalies": anomalies,
        "charts": charts,
        "summary": summary,
        "insights": insights,
        "recommendations": recommendations,
    }

    logger.info(f"Data analysis complete: {len(charts)} charts, {len(insights)} insights")
    return result


def _generate_ai_insights(
    stats: Dict,
    correlations: List,
    trends: Dict,
    anomalies: Dict,
    model: str,
) -> tuple:
    """
    Use Ollama to generate natural language insights from analysis results.

    Returns:
        Tuple of (summary, insights_list, recommendations_list).
    """
    # Build a condensed data summary for the LLM
    data_context = f"""
Dataset Profile:
- Shape: {stats['shape']['rows']} rows × {stats['shape']['columns']} columns
- Numeric columns: {', '.join(stats['numeric_columns'][:10])}
- Categorical columns: {', '.join(stats['categorical_columns'][:10])}
- Null values: {sum(stats['null_counts'].values())} total across all columns
- Memory: {stats['memory_usage_mb']} MB

Top Correlations:
{_format_correlations(correlations)}

Trends:
{_format_trends(trends)}

Anomalies:
{_format_anomalies(anomalies)}
"""

    prompt = f"""You are a senior data analyst. Based on the following dataset analysis, provide:

1. A concise executive summary paragraph (3-4 sentences)
2. Exactly 5 key insights (each one sentence, starting with "•")
3. Exactly 3 actionable recommendations (each one sentence, starting with "→")

Format your response exactly as:
SUMMARY:
<your summary>

INSIGHTS:
• <insight 1>
• <insight 2>
• <insight 3>
• <insight 4>
• <insight 5>

RECOMMENDATIONS:
→ <recommendation 1>
→ <recommendation 2>
→ <recommendation 3>

Data Analysis Results:
{data_context}"""

    try:
        response = ollama_client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.4, "num_predict": 1024},
        )
        text = response["message"]["content"]
        return _parse_ai_response(text)

    except Exception as exc:
        logger.error(f"AI insight generation failed: {exc}")
        return (
            "Analysis complete. AI summary generation failed — see raw statistics.",
            ["Data loaded and profiled successfully."],
            ["Review the statistical profile for details."],
        )


def _parse_ai_response(text: str) -> tuple:
    """Parse the structured AI response into summary, insights, and recommendations."""
    summary = ""
    insights = []
    recommendations = []

    current_section = None
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue

        if line.upper().startswith("SUMMARY:"):
            current_section = "summary"
            rest = line[8:].strip()
            if rest:
                summary = rest
            continue
        elif line.upper().startswith("INSIGHTS:"):
            current_section = "insights"
            continue
        elif line.upper().startswith("RECOMMENDATIONS:"):
            current_section = "recommendations"
            continue

        if current_section == "summary":
            summary += (" " + line) if summary else line
        elif current_section == "insights" and (line.startswith("•") or line.startswith("-") or line.startswith("*")):
            insights.append(line.lstrip("•-* ").strip())
        elif current_section == "recommendations" and (line.startswith("→") or line.startswith("-") or line.startswith("*")):
            recommendations.append(line.lstrip("→-* ").strip())

    # Fallbacks
    if not summary:
        summary = "Analysis complete. See insights below for key findings."
    if not insights:
        insights = ["Dataset profiled successfully."]
    if not recommendations:
        recommendations = ["Review the analysis results for actionable steps."]

    return summary, insights, recommendations


def _format_correlations(correlations: List) -> str:
    """Format correlation list for LLM context."""
    if not correlations:
        return "No significant correlations found."
    lines = []
    for c in correlations[:5]:
        lines.append(f"  {c['col1']} ↔ {c['col2']}: {c['correlation']} ({c['strength']})")
    return "\n".join(lines)


def _format_trends(trends: Dict) -> str:
    """Format trend results for LLM context."""
    if not trends:
        return "No trends detected."
    lines = []
    for col, t in trends.items():
        lines.append(f"  {col}: {t['direction']} ({t['strength']}, slope={t['slope']})")
    return "\n".join(lines)


def _format_anomalies(anomalies: Dict) -> str:
    """Format anomaly results for LLM context."""
    if not anomalies:
        return "No anomalies detected."
    lines = []
    for col, a in anomalies.items():
        lines.append(f"  {col}: {a['outlier_count']} outliers ({a['pct_outliers']}%)")
    return "\n".join(lines)
