"""
NEXUS AI — Workflow Executor
Executes multi-step workflows by chaining agent calls in sequence.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

from backend.config import get_settings

settings = get_settings()


# In-memory workflow execution log
_execution_logs: Dict[str, List[Dict[str, Any]]] = {}


async def execute_workflow(
    workflow_id: str,
    name: str,
    steps: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Execute a multi-step workflow by running each step sequentially.

    Supported step types:
    - analyze_file: Run data analyst agent on a file
    - generate_report: Generate a PDF/PPTX report
    - browse_web: Execute browser automation
    - send_email: Process email tasks
    - run_script: Execute a Python snippet (sandboxed)

    Args:
        workflow_id: Unique workflow identifier.
        name: Human-readable workflow name.
        steps: List of step dicts with 'step_type' and 'params'.

    Returns:
        Execution result dict with status and step results.
    """
    logger.info(f"Workflow '{name}' ({workflow_id}) starting with {len(steps)} steps")

    execution_id = str(uuid.uuid4())[:8]
    log_entries: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []

    for i, step in enumerate(steps):
        step_type = step.get("step_type", "")
        params = step.get("params", {})
        step_start = datetime.utcnow()

        log_entry = {
            "step": i + 1,
            "type": step_type,
            "status": "running",
            "started_at": step_start.isoformat(),
        }

        try:
            result = await _execute_step(step_type, params)
            log_entry["status"] = "completed"
            log_entry["result"] = result
            results.append({"step": i + 1, "type": step_type, "status": "completed", "data": result})

        except Exception as exc:
            logger.error(f"Workflow step {i+1} ({step_type}) failed: {exc}")
            log_entry["status"] = "failed"
            log_entry["error"] = str(exc)
            results.append({"step": i + 1, "type": step_type, "status": "failed", "error": str(exc)})

        log_entry["completed_at"] = datetime.utcnow().isoformat()
        log_entry["duration_s"] = (datetime.utcnow() - step_start).total_seconds()
        log_entries.append(log_entry)

    _execution_logs[workflow_id] = log_entries

    completed = sum(1 for r in results if r["status"] == "completed")
    total = len(steps)
    status = "completed" if completed == total else ("partial" if completed > 0 else "failed")

    logger.info(f"Workflow '{name}' finished: {completed}/{total} steps completed")

    return {
        "workflow_id": workflow_id,
        "execution_id": execution_id,
        "name": name,
        "status": status,
        "steps_completed": completed,
        "steps_total": total,
        "results": results,
        "log": log_entries,
    }


async def _execute_step(step_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute a single workflow step based on its type.

    Args:
        step_type: The type of step to execute.
        params: Parameters for the step.

    Returns:
        Step execution result.
    """
    if step_type == "analyze_file":
        from backend.agents.data_analyst import analyze_data
        file_path = params.get("file_path", "")
        model = params.get("model", settings.MODEL_ANALYSIS)
        return await asyncio.to_thread(analyze_data, file_path, model)

    elif step_type == "generate_report":
        from backend.agents.report_agent import generate_pdf_report
        title = params.get("title", "Report")
        sections = params.get("sections", [])
        return {"file_path": await asyncio.to_thread(generate_pdf_report, title, sections)}

    elif step_type == "browse_web":
        from backend.agents.web_agent import execute_browser_task
        instruction = params.get("instruction", "")
        return await execute_browser_task(instruction)

    elif step_type == "send_email":
        from backend.agents.email_agent import handle_email_request
        message = params.get("message", "")
        model = params.get("model", settings.MODEL_CHAT)
        return await handle_email_request(message, model)

    elif step_type == "research":
        from backend.agents.research_agent import research
        query = params.get("query", "")
        return await research(query)

    elif step_type == "run_script":
        # Sandboxed Python execution (limited)
        script = params.get("script", "")
        return await _run_sandboxed_script(script)

    else:
        raise ValueError(f"Unknown workflow step type: {step_type}")


async def _run_sandboxed_script(script: str) -> Dict[str, Any]:
    """
    Execute a Python script in a restricted sandbox.

    Args:
        script: Python code to execute.

    Returns:
        Dict with stdout output.
    """
    import io
    import contextlib

    stdout_buffer = io.StringIO()

    # Restricted builtins for safety
    safe_builtins = {
        "print": print,
        "len": len,
        "range": range,
        "str": str,
        "int": int,
        "float": float,
        "list": list,
        "dict": dict,
        "sum": sum,
        "min": min,
        "max": max,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "abs": abs,
        "round": round,
        "type": type,
        "isinstance": isinstance,
    }

    try:
        with contextlib.redirect_stdout(stdout_buffer):
            exec(script, {"__builtins__": safe_builtins})

        output = stdout_buffer.getvalue()
        return {"status": "success", "output": output}

    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def get_execution_log(workflow_id: str) -> List[Dict[str, Any]]:
    """Get the execution log for a workflow."""
    return _execution_logs.get(workflow_id, [])
