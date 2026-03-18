"""Chat API routes (FastAPI) returning initial dummy values."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Any, Dict
from app.services.chat_service import ChatService

router = APIRouter(tags=["chat"])
chat_service = ChatService()


class ChatRequest(BaseModel):
    message: str
    user: Optional[str] = "anonymous"
    ticket_id: Optional[str] = None
    action: Optional[str] = None
    conversation_context: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    response: str
    type: str
    ticket_id: Optional[str] = None
    action: Optional[str] = None
    tickets: Optional[list] = None
    conversation_context: Optional[Dict[str, Any]] = None


@router.get("/chat")
async def chat_get_info():
    return {"message": "Use POST /api/chat with JSON {message, user?, ticket_id?, action?}"}

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    if not payload.message:
        raise HTTPException(status_code=400, detail="Message is required")

    # Use the enhanced agent graph for all chat processing
    from app.services.agent_graph import get_agent
    
    try:
        agent = get_agent()
        result: Dict[str, Any] = agent.run(
            message=payload.message,
            user=payload.user or "anonymous",
            ticket_id=payload.ticket_id,
            action=payload.action,
            conversation_context=payload.conversation_context
        )
    except Exception as e:
        # Fallback to legacy chat service if agent fails
        if payload.ticket_id and payload.action:
            result = chat_service.handle_comment_validation(
                payload.message, payload.ticket_id, payload.action, payload.user or "anonymous"
            )
        else:
            result = chat_service.process_message(payload.message, payload.user or "anonymous")

    # Ensure required keys
    result.setdefault("response", "")
    result.setdefault("type", "help")
    
    return ChatResponse(**result)


@router.get("/chat/health")
async def health_check():
    return {"status": "healthy", "service": "chat_api"}
