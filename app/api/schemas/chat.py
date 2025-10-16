from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Intent(str, Enum):
    """High-level intents the orchestrator can detect."""

    KNOWLEDGE_BASE = "knowledge_base"
    WEB = "web"
    MIXED = "mixed"


class ChatMessage(BaseModel):
    """Represents a single conversational turn."""

    role: Literal["user", "assistant", "system"]
    content: str


class ToolResult(BaseModel):
    """Metadata for tool usage included in responses."""

    tool: str
    summary: str = Field(..., description="Short summary of the tool's contribution.")
    reference: Optional[str] = Field(
        default=None, description="Source reference such as URL or document chunk identifier."
    )


class ChatRequest(BaseModel):
    """Incoming chat request payload."""

    query: str = Field(..., description="User query or conversational input.")
    top_k: int = Field(default=3, ge=1, le=10)
    history: Optional[List[ChatMessage]] = Field(
        default=None, description="Optional previous conversation turns, oldest first."
    )


class ChatResponse(BaseModel):
    """Response returned to the client."""

    answer: str
    intent: Intent
    model: str
    tool_results: List[ToolResult] = Field(default_factory=list)
