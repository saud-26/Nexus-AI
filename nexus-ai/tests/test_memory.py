import pytest
import uuid
from backend.memory.short_term import ChatMemory
from backend.memory.long_term import store_document, search_documents
from backend.memory.user_prefs import set_preference, get_preference

def test_short_term_memory():
    """Test short-term deque buffer memory."""
    session_id = f"test_session_{uuid.uuid4().hex[:8]}"
    memory = ChatMemory(session_id=session_id)
    
    memory.add_message("user", "Hello Nexus")
    memory.add_message("assistant", "Greetings, how can I help?")
    
    history = memory.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello Nexus"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Greetings, how can I help?"
    
    memory.clear()
    assert len(memory.get_history()) == 0

def test_user_preferences():
    """Test SQLite-backed user preferences."""
    user_id = "test_user_1"
    
    set_preference(user_id, "theme", "dark")
    theme = get_preference(user_id, "theme")
    
    assert theme == "dark"
    
    # Overwrite
    set_preference(user_id, "theme", "light")
    theme = get_preference(user_id, "theme")
    assert theme == "light"
