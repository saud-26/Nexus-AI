import os
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

from backend.analytics.data_engine import load_file, profile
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
        df = load_file(request.file_path)
        profile_data = profile(df)
        
        return {
            "status": "success",
            "profile": profile_data
        }
    except Exception as e:
        logger.error(f"Data analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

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
