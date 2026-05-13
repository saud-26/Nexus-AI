import os
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.analytics.data_engine import business_chart, load_file, profile
from backend.agents.data_analyst import analyze_data
from backend.config import get_settings
from loguru import logger

settings = get_settings()
router = APIRouter(prefix="/data", tags=["data"])

class AnalysisRequest(BaseModel):
    file_path: str
    target_column: str = None
    time_column: str = None

@router.post("/analyze")
async def analyze_data_file(request: AnalysisRequest):
    """
    Perform a complete profiling analysis on a dataset.
    """
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail="Data file not found")
        
    try:
        analysis = analyze_data(request.file_path)
        df = load_file(request.file_path)
        profile_data = _profile_for_ui(analysis["stats"])
        
        return {
            "status": "success",
            "profile": profile_data,
            "summary": analysis.get("summary", ""),
            "insights": analysis.get("insights", []),
            "recommendations": analysis.get("recommendations", []),
            "correlations": analysis.get("correlations", []),
            "trends": analysis.get("trends", {}),
            "anomalies": analysis.get("anomalies", {}),
            "charts": analysis.get("charts", []),
            "business_chart": business_chart(df),
        }
    except Exception as e:
        logger.error(f"Data analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _profile_for_ui(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Add compact fields expected by the frontend while keeping the full profile."""
    numeric_summary: Dict[str, Dict[str, Any]] = {}
    describe = stats.get("describe", {})
    for column in stats.get("numeric_columns", []):
        column_stats = describe.get(column, {})
        numeric_summary[column] = {
            "mean": column_stats.get("mean", 0),
            "min": column_stats.get("min", 0),
            "max": column_stats.get("max", 0),
        }

    return {
        **stats,
        "rows": stats.get("shape", {}).get("rows", 0),
        "columns": stats.get("shape", {}).get("columns", 0),
        "missing_values": stats.get("null_counts", {}),
        "numeric_summary": numeric_summary,
    }

@router.post("/forecast")
async def generate_forecast(request: AnalysisRequest):
    """
    Generate time-series forecast for a dataset.
    """
    if not request.time_column or not request.target_column:
        raise HTTPException(status_code=400, detail="Time column and target column required for forecast")
        
    try:
        from backend.analytics.forecasting import TimeSeriesForecaster
        df = load_file(request.file_path)
        forecaster = TimeSeriesForecaster(df, request.time_column, request.target_column)
        
        forecast = forecaster.forecast_arima()
        
        return {
            "status": "success",
            "forecast": forecast
        }
    except Exception as e:
        logger.error(f"Forecast generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
