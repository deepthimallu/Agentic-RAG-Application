"""Pydantic models for chat request/response."""

from typing import Any, Optional
from pydantic import BaseModel, Field
import uuid


class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' | 'assistant' | 'system'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    message: str = Field(..., description="The user's question")
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Conversation session ID for memory continuity",
    )
    stream: bool = Field(default=False, description="Enable SSE streaming")
    history: list[ChatMessage] = Field(default=[], description="Conversation history")
    metadata: dict[str, Any] = Field(default={}, description="Optional metadata")


class Source(BaseModel):
    document_id: str
    filename: str
    page: Optional[int] = None
    section: Optional[str] = None
    text_snippet: str
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Generated answer")
    session_id: str
    sources: list[Source] = Field(default=[], description="Source citations")
    agent_trace: dict[str, Any] = Field(default={}, description="Agent reasoning trace")
    tokens_used: Optional[int] = None
    latency_ms: Optional[float] = None


class StreamChunk(BaseModel):
    content: str
    done: bool = False
    sources: Optional[list[Source]] = None
