from fastapi import APIRouter, Depends

from app.api.schemas import ChatRequest, ChatResponse
from app.dependencies import get_orchestrator
from app.services.orchestrator import MultiAgentOrchestrator

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    payload: ChatRequest,
    orchestrator: MultiAgentOrchestrator = Depends(get_orchestrator),
) -> ChatResponse:
    return await orchestrator.handle_chat(payload)
