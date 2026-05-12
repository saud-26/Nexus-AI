from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any

from backend.models.schemas import ChatRequest, ChatResponse
from backend.agents.orchestrator import route_and_execute
from backend.memory.short_term import short_term_memory
from loguru import logger

from datetime import datetime
from backend.models.db import SessionLocal, ConversationRecord, sync_to_supabase

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Main chat endpoint for handling all natural language requests.
    Routes to the orchestrator for intent classification and execution.
    """
    logger.info(f"Received chat request: session_id={request.session_id}, msg={request.message[:50]}...")
    
    # 1. Save User Message to DB & STM
    short_term_memory.add_message(request.session_id, "user", request.message)
    
    user_msg_record = {
        "session_id": request.session_id,
        "role": "user",
        "content": request.message,
        "created_at": datetime.utcnow()
    }
    with SessionLocal() as db:
        db.add(ConversationRecord(**user_msg_record))
        db.commit()
    sync_to_supabase("conversations", user_msg_record)

    try:
        response = await route_and_execute(request.message, request.session_id)
        
        # 2. Save Assistant Response to DB & STM
        # Use dictionary access since route_and_execute returns a dict
        assistant_content = response.get("response", "")
        assistant_model = response.get("model", "unknown")

        short_term_memory.add_message(request.session_id, "assistant", assistant_content)
        
        assistant_msg_record = {
            "session_id": request.session_id,
            "role": "assistant",
            "content": assistant_content,
            "model": assistant_model,
            "created_at": datetime.utcnow()
        }
        with SessionLocal() as db:
            db.add(ConversationRecord(**assistant_msg_record))
            db.commit()
        sync_to_supabase("conversations", assistant_msg_record)

        return response
    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/history/{session_id}")
async def get_chat_history(session_id: str):
    """Retrieve chat history for a session."""
    return {"session_id": session_id, "history": short_term_memory.get_messages(session_id)}

@router.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """Clear chat history for a session."""
    short_term_memory.clear(session_id)
    return {"status": "success", "message": f"Cleared history for session {session_id}"}
