"""
NEXUS AI — Database Layer
Supabase client initialization with SQLite fallback via SQLAlchemy.
Defines all table schemas and provides async session factory.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

from loguru import logger
from sqlalchemy import (
    Column, DateTime, Float, Integer, String, Text, JSON,
    create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings

settings = get_settings()


# ── SQLAlchemy Base ───────────────────────────────────────────────────

class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


# ── Table Definitions ────────────────────────────────────────────────

class ConversationRecord(Base):
    """Stores every chat message for audit and history."""
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), index=True, nullable=False)
    role = Column(String(20), nullable=False)  # user | assistant | system
    content = Column(Text, nullable=False)
    model = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class UploadedFile(Base):
    """Metadata for every file uploaded to the platform."""
    __tablename__ = "uploaded_files"

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_id = Column(String(64), unique=True, index=True, nullable=False)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)
    path = Column(Text, nullable=False)
    size_bytes = Column(Integer, default=0)
    summary = Column(Text, nullable=True)
    insights = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class TaskRecord(Base):
    """Scheduled or manual tasks."""
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(200), nullable=False)
    trigger_type = Column(String(20), default="manual")
    cron_expr = Column(String(100), nullable=True)
    steps_json = Column(JSON, nullable=True)
    status = Column(String(20), default="pending")
    last_run = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class WorkflowRecord(Base):
    """Multi-step automated workflows."""
    __tablename__ = "workflows"

    id = Column(Integer, primary_key=True, autoincrement=True)
    workflow_id = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(200), nullable=False)
    steps_json = Column(JSON, nullable=True)
    trigger = Column(String(20), default="manual")
    cron_expr = Column(String(100), nullable=True)
    status = Column(String(20), default="pending")
    last_run = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ReportRecord(Base):
    """Generated report metadata."""
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    report_id = Column(String(64), unique=True, index=True, nullable=False)
    report_type = Column(String(20), nullable=False)
    title = Column(String(200), nullable=False)
    file_path = Column(Text, nullable=False)
    file_id = Column(String(64), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class UserPreference(Base):
    """Key-value preferences per user."""
    __tablename__ = "user_preferences"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), index=True, nullable=False, default="default")
    key = Column(String(100), nullable=False)
    value = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ── Engine & Session ─────────────────────────────────────────────────

def _build_sqlite_url() -> str:
    """Build SQLite connection URL from settings."""
    db_path = settings.SQLITE_URL
    if not db_path.startswith("sqlite"):
        db_path = f"sqlite:///{db_path}"
    return db_path


engine = create_engine(
    _build_sqlite_url(),
    echo=settings.is_dev,
    connect_args={"check_same_thread": False},
)

# Enable WAL mode for better concurrent access on SQLite
@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized (SQLite fallback)")


def get_db() -> Session:
    """Yield a database session for dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Supabase Client (optional) ───────────────────────────────────────

_supabase_client = None


def get_supabase():
    """
    Return Supabase client if credentials are configured.
    Falls back to None so the app can run without Supabase.
    """
    global _supabase_client
    if _supabase_client is not None:
        return _supabase_client

    if settings.SUPABASE_URL and settings.SUPABASE_KEY and \
       settings.SUPABASE_URL != "your_supabase_project_url" and \
       settings.SUPABASE_KEY != "your_supabase_anon_key":
        try:
            from supabase import create_client
            _supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
            logger.info("Supabase client connected")
        except Exception as exc:
            logger.warning(f"Supabase connection failed, using SQLite fallback: {exc}")
            _supabase_client = None
    else:
        logger.info("Supabase not configured — using SQLite fallback")
        _supabase_client = None

    return _supabase_client


def sync_to_supabase(table_name: str, data: dict):
    """
    Mirror a database record to Supabase if the client is available.
    """
    client = get_supabase()
    if client:
        try:
            # Remove SQLAlchemy internal state if present
            clean_data = {k: v for k, v in data.items() if not k.startswith('_')}
            # Convert datetime to string for JSON
            for k, v in clean_data.items():
                if isinstance(v, datetime):
                    clean_data[k] = v.isoformat()
            
            client.table(table_name).insert(clean_data).execute()
            logger.debug(f"Synced record to Supabase table: {table_name}")
        except Exception as e:
            logger.warning(f"Failed to sync to Supabase: {e}")
