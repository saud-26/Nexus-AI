import psutil
import ollama
from fastapi import APIRouter, HTTPException
from loguru import logger

from backend.config import get_settings

settings = get_settings()
router = APIRouter(prefix="/system", tags=["system"])

@router.get("/health")
async def get_system_health():
    """
    Get system health and resource utilization.
    Optimized for monitoring RTX 3050 and 16GB RAM limits.
    """
    try:
        cpu_usage = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        # Determine ollama connection status
        ollama_status = "offline"
        try:
            ollama.list()
            ollama_status = "online"
        except Exception:
            pass

        return {
            "status": "healthy",
            "cpu_usage_percent": cpu_usage,
            "memory_usage_percent": memory.percent,
            "memory_available_mb": memory.available / (1024 * 1024),
            "ollama_status": ollama_status,
            "gpu": "RTX 3050 (Target)" # Simplified as pynvml is not required for MVP
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models")
async def list_models():
    """List available Ollama models."""
    try:
        models = ollama.list()
        return {"models": models.get('models', [])}
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail="Failed to connect to Ollama")
