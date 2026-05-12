"""
NEXUS AI — Short-Term Memory
In-session conversation buffer keyed by session_id.
Keeps the last N message turns for context injection into LLM calls.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List

from loguru import logger

MAX_TURNS = 20  # Maximum conversation turns to retain per session


@dataclass
class Turn:
    """A single conversation turn."""
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ShortTermMemory:
    """
    Thread-safe in-memory conversation buffer.
    Stores the most recent MAX_TURNS messages per session.
    """

    def __init__(self, max_turns: int = MAX_TURNS) -> None:
        self._store: Dict[str, Deque[Turn]] = defaultdict(lambda: deque(maxlen=max_turns))
        self._max_turns = max_turns
        logger.info(f"Short-term memory initialized (max {max_turns} turns/session)")

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a message to the session buffer."""
        turn = Turn(role=role, content=content)
        self._store[session_id].append(turn)
        logger.debug(f"STM [{session_id}] +{role}: {content[:60]}…")

    def get_context(self, session_id: str) -> str:
        """
        Return the full conversation history for this session
        formatted as a prompt-friendly string.
        """
        turns = self._store.get(session_id)
        if not turns:
            return ""

        lines: List[str] = []
        for t in turns:
            prefix = "User" if t.role == "user" else "Assistant"
            lines.append(f"{prefix}: {t.content}")
        return "\n".join(lines)

    def get_messages(self, session_id: str) -> List[Dict[str, str]]:
        """Return raw message dicts for the session (role + content)."""
        turns = self._store.get(session_id)
        if not turns:
            return []
        return [{"role": t.role, "content": t.content, "timestamp": t.timestamp} for t in turns]

    def clear(self, session_id: str) -> None:
        """Remove all messages for a session."""
        if session_id in self._store:
            del self._store[session_id]
            logger.info(f"STM [{session_id}] cleared")

    def session_count(self) -> int:
        """Return the number of active sessions."""
        return len(self._store)

    def message_count(self, session_id: str) -> int:
        """Return the number of messages in a session."""
        return len(self._store.get(session_id, []))


# Singleton instance
short_term_memory = ShortTermMemory()
