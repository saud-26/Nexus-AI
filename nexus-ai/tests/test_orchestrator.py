import pytest
from unittest.mock import patch, MagicMock
from backend.agents.orchestrator import _classify_intent
from backend.models.schemas import ChatRequest

@pytest.mark.asyncio
async def test_intent_classification():
    """Test the LLM-based intent classification."""
    
    # We will mock the Ollama client to return predefined classifications
    with patch('backend.agents.orchestrator.ollama_client.chat') as mock_chat:
        
        # Test Data Analysis Intent
        mock_chat.return_value = {"message": {"content": '{"intent": "data_analysis", "confidence": 0.95}'}}
        result = await _classify_intent("Analyze the sales_data.csv file.")
        assert result["intent"] == "data_analysis"
        
        # Test Web Research Intent
        mock_chat.return_value = {"message": {"content": '{"intent": "web_research", "confidence": 0.9}'}}
        result = await _classify_intent("Find the latest news about AI.")
        assert result["intent"] == "web_research"
        
        # Test Automation Intent
        mock_chat.return_value = {"message": {"content": '{"intent": "automation", "confidence": 0.85}'}}
        result = await _classify_intent("Go to youtube and search for python tutorials.")
        assert result["intent"] == "automation"
        
        # Test General Chat Intent
        mock_chat.return_value = {"message": {"content": '{"intent": "general_chat", "confidence": 0.99}'}}
        result = await _classify_intent("Hello, how are you?")
        assert result["intent"] == "general_chat"
