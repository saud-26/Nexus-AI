"""
NEXUS AI — Application Configuration
Centralized settings management using Pydantic BaseSettings.
Loads from .env file with sensible defaults for local development.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root is two levels up from this file (nexus-ai/)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Master configuration for the Nexus AI platform."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Ollama LLM Backend ---
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:latest"
    OLLAMA_EMBEDDING_MODEL: str = "llama3.2:latest"

    # --- Model Routing ---
    MODEL_CHAT: str = "llama3.2:latest"
    MODEL_ANALYSIS: str = "mistral:7b-instruct-q4_K_M"
    MODEL_MULTILINGUAL: str = "gemma4:latest"
    MODEL_CODE: str = "codellama:7b-code-q4_K_M"

    # --- Supabase ---
    SUPABASE_URL: str = ""
    SUPABASE_KEY: str = ""

    # --- ChromaDB ---
    CHROMA_PERSIST_DIR: str = str(BASE_DIR / "data" / "chroma")

    # --- Redis ---
    REDIS_URL: str = "redis://localhost:6379"

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    # --- LLM Parameters ---
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.7

    # --- App ---
    APP_ENV: Literal["development", "staging", "production"] = "development"

    # --- Google OAuth ---
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_CLIENT_SECRET_FILE: str = ""
    GMAIL_REDIRECT_URI: str = "http://localhost:8080/"

    # --- Security ---
    SECRET_KEY: str = "change-me-in-production"

    # --- URLs ---
    FRONTEND_URL: str = "http://localhost:8501"
    BACKEND_URL: str = "http://localhost:8000"

    # --- Paths ---
    UPLOAD_DIR: str = str(BASE_DIR / "data" / "uploads")
    REPORTS_DIR: str = str(BASE_DIR / "data" / "reports")
    CACHE_DIR: str = str(BASE_DIR / "data" / "cache")
    LOG_DIR: str = str(BASE_DIR / "logs")

    # --- SQLite Fallback ---
    SQLITE_URL: str = str(BASE_DIR / "data" / "nexus.db")

    @property
    def is_dev(self) -> bool:
        """Check if running in development mode."""
        return self.APP_ENV == "development"

    def ensure_directories(self) -> None:
        """Create all required data directories on startup."""
        for dir_path in [
            self.UPLOAD_DIR,
            self.REPORTS_DIR,
            self.CACHE_DIR,
            self.CHROMA_PERSIST_DIR,
            self.LOG_DIR,
        ]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings singleton."""
    settings = Settings()
    settings.ensure_directories()
    return settings
