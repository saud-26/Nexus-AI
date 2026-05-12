"""
NEXUS AI — Master Orchestrator Agent
Intelligent task router that classifies user intent and delegates to specialist agents.
Uses LangGraph-style state management for multi-step workflows.
"""

from __future__ import annotations

import asyncio
import re
from enum import Enum
from typing import Any, Dict, Optional

from loguru import logger

from backend.config import get_settings

settings = get_settings()


class TaskType(str, Enum):
    """Classified task categories."""
    CHAT = "chat"
    DATA_ANALYSIS = "data_analysis"
    FILE_ANALYSIS = "file_analysis"
    EMAIL = "email"
    BROWSER = "browser"
    RESEARCH = "research"
    VOICE = "voice"
    REPORT = "report"
    CODE = "code"
    WORKFLOW = "workflow"
    UNKNOWN = "unknown"


# ── Intent Classification Keywords ───────────────────────────────────

INTENT_PATTERNS: Dict[TaskType, list] = {
    TaskType.DATA_ANALYSIS: [
        r"\b(analy[sz]e|csv|excel|xlsx|data|chart|graph|trend|forecast|kpi|statistics|correlat)\b",
    ],
    TaskType.FILE_ANALYSIS: [
        r"\b(pdf|docx|document|extract|summarize\s+file|read\s+file|parse)\b",
    ],
    TaskType.EMAIL: [
        r"\b(email|gmail|inbox|send\s+mail|draft|reply|compose)\b",
    ],
    TaskType.BROWSER: [
        r"\b(browse|navigate|click|fill\s+form|scrape|screenshot|open\s+website|web\s+page)\b",
    ],
    TaskType.RESEARCH: [
        r"\b(research|search|find\s+information|look\s+up|investigate|what\s+is|who\s+is)\b",
    ],
    TaskType.VOICE: [
        r"\b(voice|speak|listen|record|transcribe|dictate|say)\b",
    ],
    TaskType.REPORT: [
        r"\b(report|presentation|pptx|powerpoint|generate\s+pdf|executive\s+summary)\b",
    ],
    TaskType.CODE: [
        r"\b(code|program|script|function|debug|implement|refactor|python|javascript)\b",
    ],
}


def classify_intent(message: str) -> TaskType:
    """
    Classify user message into a task type using keyword pattern matching.

    Args:
        message: The user's input message.

    Returns:
        Detected TaskType enum value.
    """
    message_lower = message.lower().strip()

    scores: Dict[TaskType, int] = {}
    for task_type, patterns in INTENT_PATTERNS.items():
        score = 0
        for pattern in patterns:
            matches = re.findall(pattern, message_lower)
            score += len(matches)
        if score > 0:
            scores[task_type] = score

    if not scores:
        return TaskType.CHAT

    # Return the highest-scoring task type
    best = max(scores, key=scores.get)
    logger.info(f"Intent classified: '{message[:50]}…' → {best.value} (scores: {scores})")
    return best


def select_model(task_type: TaskType) -> str:
    """
    Select the optimal Ollama model based on the task type.

    - Chat/general: llama3
    - Analysis: mistral
    - Code: deepseek-coder
    - Multilingual: qwen2.5

    Args:
        task_type: The classified task type.

    Returns:
        Model name string for Ollama.
    """
    model_map = {
        TaskType.CHAT: settings.MODEL_CHAT,
        TaskType.DATA_ANALYSIS: settings.MODEL_ANALYSIS,
        TaskType.FILE_ANALYSIS: settings.MODEL_ANALYSIS,
        TaskType.EMAIL: settings.MODEL_CHAT,
        TaskType.BROWSER: settings.MODEL_CHAT,
        TaskType.RESEARCH: settings.MODEL_ANALYSIS,
        TaskType.VOICE: settings.MODEL_CHAT,
        TaskType.REPORT: settings.MODEL_ANALYSIS,
        TaskType.CODE: settings.MODEL_CODE,
        TaskType.WORKFLOW: settings.MODEL_CHAT,
        TaskType.UNKNOWN: settings.MODEL_CHAT,
    }
    model = model_map.get(task_type, settings.OLLAMA_MODEL)
    logger.debug(f"Model selected for {task_type.value}: {model}")
    return model


async def route_and_execute(
    message: str,
    session_id: str = "default",
    file_path: Optional[str] = None,
    extra_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Master routing function. Classifies intent, selects model, and delegates
    to the appropriate specialist agent.

    Args:
        message: User's input message.
        session_id: Session identifier for memory context.
        file_path: Optional file path for file-related tasks.
        extra_context: Additional context parameters.

    Returns:
        Dictionary with agent response, including type, model used, and result.
    """
    task_type = classify_intent(message)
    model = select_model(task_type)
    context = extra_context or {}

    logger.info(f"Orchestrator routing: type={task_type.value}, model={model}, session={session_id}")

    result: Dict[str, Any] = {
        "task_type": task_type.value,
        "model": model,
        "session_id": session_id,
    }

    try:
        if task_type == TaskType.DATA_ANALYSIS and file_path:
            from backend.agents.data_analyst import analyze_data
            analysis = await asyncio.to_thread(analyze_data, file_path, model)
            result["response"] = analysis.get("summary", "Analysis complete.")
            result["data"] = analysis

        elif task_type == TaskType.FILE_ANALYSIS and file_path:
            from backend.agents.file_agent import analyze_file
            analysis = await asyncio.to_thread(analyze_file, file_path, model)
            result["response"] = analysis.get("summary", "File analysis complete.")
            result["data"] = analysis

        elif task_type == TaskType.EMAIL:
            from backend.agents.email_agent import handle_email_request
            email_result = await handle_email_request(message, model)
            result["response"] = email_result.get("summary", "Email task complete.")
            result["data"] = email_result

        elif task_type == TaskType.BROWSER:
            from backend.agents.web_agent import execute_browser_task
            browser_result = await execute_browser_task(message, model)
            result["response"] = browser_result.get("summary", "Browser task complete.")
            result["data"] = browser_result

        elif task_type == TaskType.RESEARCH:
            from backend.agents.research_agent import research
            research_result = await research(message, model)
            result["response"] = research_result.get("summary", "Research complete.")
            result["data"] = research_result

        elif task_type == TaskType.REPORT:
            from backend.agents.report_agent import generate_report_text
            report_result = await asyncio.to_thread(generate_report_text, message, model)
            result["response"] = report_result
            result["data"] = {"text": report_result}

        elif task_type == TaskType.CODE:
            # Code tasks use deepseek-coder via direct Ollama call
            result = await _handle_chat(message, session_id, model)

        else:
            # Default: chat
            result = await _handle_chat(message, session_id, model)

    except Exception as exc:
        logger.error(f"Orchestrator execution failed: {exc}")
        result["response"] = f"I encountered an error processing your request: {str(exc)}"
        result["error"] = str(exc)

    return result


async def _handle_chat(message: str, session_id: str, model: str) -> Dict[str, Any]:
    """
    Handle a standard chat request through Ollama.

    Args:
        message: User message.
        session_id: Session ID for memory.
        model: Ollama model to use.

    Returns:
        Response dictionary.
    """
    import ollama as ollama_client
    from backend.memory.short_term import short_term_memory
    from backend.memory import long_term as ltm

    # Build context from short-term memory
    context = short_term_memory.get_context(session_id)

    # Retrieve relevant long-term memories
    ltm_results = ltm.search(message, n_results=5)
    ltm_context = ""
    if ltm_results:
        ltm_snippets = [r["content"] for r in ltm_results[:3]]
        ltm_context = "\n\nRelevant past context:\n" + "\n".join(ltm_snippets)

    system_prompt = (
        "You are Nexus AI, an intelligent business operating system assistant. "
        "You help users with data analysis, file processing, email management, "
        "web research, report generation, and general tasks. "
        "Be concise, professional, and actionable in your responses."
    )

    if context:
        system_prompt += f"\n\nRecent conversation:\n{context}"
    if ltm_context:
        system_prompt += ltm_context

    try:
        client = ollama_client.AsyncClient(host=settings.OLLAMA_BASE_URL)
        response = await client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message},
            ],
            options={"temperature": settings.TEMPERATURE, "num_predict": settings.MAX_TOKENS},
        )

        reply = response["message"]["content"]

        # Update memories
        short_term_memory.add_message(session_id, "user", message)
        short_term_memory.add_message(session_id, "assistant", reply)
        ltm.store(session_id, f"User: {message}\nAssistant: {reply}")

        return {
            "task_type": "chat",
            "model": model,
            "session_id": session_id,
            "response": reply,
            "tokens_used": response.get("eval_count", None),
        }

    except Exception as exc:
        logger.error(f"Chat via Ollama failed: {exc}")
        return {
            "task_type": "chat",
            "model": model,
            "session_id": session_id,
            "response": f"Failed to get response from Ollama: {str(exc)}",
            "error": str(exc),
        }
