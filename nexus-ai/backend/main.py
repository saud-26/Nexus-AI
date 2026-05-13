"""
NEXUS AI — Main API Entrypoint
Initializes FastAPI, connects database, and sets up routes.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.config import get_settings
from backend.models.db import init_db
from backend.automation.scheduler import start_scheduler, stop_scheduler

from backend.api.routes import chat, data, files, system

settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting NEXUS AI platform...")
    init_db()
    start_scheduler()
    yield
    # Shutdown
    logger.info("Shutting down NEXUS AI platform...")
    stop_scheduler()

app = FastAPI(
    title="NEXUS AI",
    version="1.0.0",
    description="Autonomous Local AI Business Operating System",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat.router, prefix="/api/v1")
app.include_router(data.router, prefix="/api/v1")
app.include_router(files.router, prefix="/api/v1")
app.include_router(system.router, prefix="/api/v1")

@app.get("/")
async def root():
    return {
        "name": "NEXUS AI",
        "status": "online",
        "docs_url": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
