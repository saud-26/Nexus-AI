"""
NEXUS AI — User Preferences Storage
Key-value preference store backed by SQLite (with optional Supabase sync).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy import select

from backend.config import get_settings
from backend.models.db import SessionLocal, UserPreference

settings = get_settings()


def get(user_id: str = "default", key: str = "") -> Optional[str]:
    """
    Retrieve a single preference value.

    Args:
        user_id: The user identifier (default for single-user mode).
        key: The preference key to look up.

    Returns:
        The preference value string, or None if not found.
    """
    try:
        with SessionLocal() as db:
            row = db.execute(
                select(UserPreference).where(
                    UserPreference.user_id == user_id,
                    UserPreference.key == key,
                )
            ).scalar_one_or_none()
            return row.value if row else None
    except Exception as exc:
        logger.error(f"Failed to get preference [{user_id}/{key}]: {exc}")
        return None


def set(user_id: str = "default", key: str = "", value: str = "") -> bool:
    """
    Set (create or update) a preference value.

    Args:
        user_id: The user identifier.
        key: The preference key.
        value: The value to store.

    Returns:
        True if successful, False otherwise.
    """
    try:
        with SessionLocal() as db:
            row = db.execute(
                select(UserPreference).where(
                    UserPreference.user_id == user_id,
                    UserPreference.key == key,
                )
            ).scalar_one_or_none()

            if row:
                row.value = value
                row.updated_at = datetime.utcnow()
            else:
                db.add(UserPreference(
                    user_id=user_id,
                    key=key,
                    value=value,
                    updated_at=datetime.utcnow(),
                ))
            db.commit()
            logger.debug(f"Pref set [{user_id}/{key}] = {value[:50]}")
            return True
    except Exception as exc:
        logger.error(f"Failed to set preference [{user_id}/{key}]: {exc}")
        return False


def get_all(user_id: str = "default") -> Dict[str, str]:
    """
    Retrieve all preferences for a user as a dict.

    Args:
        user_id: The user identifier.

    Returns:
        Dictionary mapping preference keys to values.
    """
    try:
        with SessionLocal() as db:
            rows = db.execute(
                select(UserPreference).where(UserPreference.user_id == user_id)
            ).scalars().all()
            return {row.key: row.value for row in rows}
    except Exception as exc:
        logger.error(f"Failed to get all preferences for [{user_id}]: {exc}")
        return {}


def delete(user_id: str = "default", key: str = "") -> bool:
    """
    Delete a specific preference.

    Args:
        user_id: The user identifier.
        key: The preference key to delete.

    Returns:
        True if deleted, False otherwise.
    """
    try:
        with SessionLocal() as db:
            row = db.execute(
                select(UserPreference).where(
                    UserPreference.user_id == user_id,
                    UserPreference.key == key,
                )
            ).scalar_one_or_none()
            if row:
                db.delete(row)
                db.commit()
                logger.debug(f"Pref deleted [{user_id}/{key}]")
                return True
            return False
    except Exception as exc:
        logger.error(f"Failed to delete preference [{user_id}/{key}]: {exc}")
        return False


# ── Default Preferences ──────────────────────────────────────────────

DEFAULT_PREFS: Dict[str, str] = {
    "preferred_model": "llama3:8b-instruct-q4_K_M",
    "language": "en",
    "theme": "dark",
    "temperature": "0.7",
    "max_tokens": "2048",
    "voice_enabled": "false",
    "tts_voice": "en_US-lessac-medium",
    "notifications_enabled": "true",
}


def ensure_defaults(user_id: str = "default") -> None:
    """
    Initialize default preferences for a user if they don't exist.

    Args:
        user_id: The user identifier.
    """
    existing = get_all(user_id)
    for key, value in DEFAULT_PREFS.items():
        if key not in existing:
            set(user_id, key, value)
    logger.info(f"Default preferences ensured for user '{user_id}'")
