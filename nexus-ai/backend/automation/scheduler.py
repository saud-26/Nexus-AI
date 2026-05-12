"""
NEXUS AI — Task Scheduler
APScheduler-based async task scheduling with SQLite jobstore persistence.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from loguru import logger

from backend.config import get_settings

settings = get_settings()

# Persistent job store using SQLite
jobstores = {
    "default": SQLAlchemyJobStore(
        url=f"sqlite:///{settings.SQLITE_URL}" if not settings.SQLITE_URL.startswith("sqlite") else settings.SQLITE_URL
    )
}

scheduler = AsyncIOScheduler(jobstores=jobstores)

# In-memory task registry for tracking status
_task_registry: Dict[str, Dict[str, Any]] = {}


def start_scheduler() -> None:
    """Start the APScheduler background scheduler."""
    if not scheduler.running:
        scheduler.start()
        logger.info("APScheduler started with SQLite jobstore")


def stop_scheduler() -> None:
    """Gracefully shutdown the scheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("APScheduler stopped")


def add_task(
    name: str,
    func: Callable,
    trigger_type: str = "manual",
    cron_expr: Optional[str] = None,
    interval_seconds: Optional[int] = None,
    args: Optional[list] = None,
    kwargs: Optional[dict] = None,
) -> str:
    """
    Register and schedule a task.

    Args:
        name: Human-readable task name.
        func: The callable to execute.
        trigger_type: 'manual', 'cron', or 'interval'.
        cron_expr: Cron expression string (e.g., '0 9 * * *').
        interval_seconds: Interval in seconds for interval triggers.
        args: Positional arguments for the function.
        kwargs: Keyword arguments for the function.

    Returns:
        Generated task ID.
    """
    task_id = str(uuid.uuid4())[:8]

    if trigger_type == "cron" and cron_expr:
        parts = cron_expr.split()
        trigger = CronTrigger(
            minute=parts[0] if len(parts) > 0 else "*",
            hour=parts[1] if len(parts) > 1 else "*",
            day=parts[2] if len(parts) > 2 else "*",
            month=parts[3] if len(parts) > 3 else "*",
            day_of_week=parts[4] if len(parts) > 4 else "*",
        )
        scheduler.add_job(
            func,
            trigger=trigger,
            id=task_id,
            name=name,
            args=args or [],
            kwargs=kwargs or {},
            replace_existing=True,
        )
        logger.info(f"Task '{name}' scheduled with cron: {cron_expr}")

    elif trigger_type == "interval" and interval_seconds:
        scheduler.add_job(
            func,
            trigger=IntervalTrigger(seconds=interval_seconds),
            id=task_id,
            name=name,
            args=args or [],
            kwargs=kwargs or {},
            replace_existing=True,
        )
        logger.info(f"Task '{name}' scheduled every {interval_seconds}s")

    _task_registry[task_id] = {
        "task_id": task_id,
        "name": name,
        "trigger_type": trigger_type,
        "cron_expr": cron_expr,
        "status": "scheduled" if trigger_type != "manual" else "pending",
        "last_run": None,
        "created_at": datetime.utcnow().isoformat(),
    }

    return task_id


def run_task_now(task_id: str) -> bool:
    """
    Immediately execute a registered task.

    Args:
        task_id: The task identifier.

    Returns:
        True if the job was triggered, False if not found.
    """
    job = scheduler.get_job(task_id)
    if job:
        job.modify(next_run_time=datetime.utcnow())
        _task_registry[task_id]["status"] = "running"
        _task_registry[task_id]["last_run"] = datetime.utcnow().isoformat()
        logger.info(f"Task {task_id} triggered for immediate execution")
        return True

    logger.warning(f"Task {task_id} not found in scheduler")
    return False


def remove_task(task_id: str) -> bool:
    """
    Remove a scheduled task.

    Args:
        task_id: The task identifier.

    Returns:
        True if removed, False if not found.
    """
    try:
        scheduler.remove_job(task_id)
        _task_registry.pop(task_id, None)
        logger.info(f"Task {task_id} removed")
        return True
    except Exception:
        _task_registry.pop(task_id, None)
        return False


def list_tasks() -> List[Dict[str, Any]]:
    """
    List all registered tasks with their status.

    Returns:
        List of task status dictionaries.
    """
    tasks = []
    for task_id, info in _task_registry.items():
        job = scheduler.get_job(task_id)
        if job:
            info["next_run"] = str(job.next_run_time) if job.next_run_time else None
        tasks.append(info)
    return tasks


def get_task(task_id: str) -> Optional[Dict[str, Any]]:
    """Get details for a specific task."""
    return _task_registry.get(task_id)
