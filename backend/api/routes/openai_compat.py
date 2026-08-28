"""
OpenAI-compatible API endpoints.
OpenWebUI uses these to interact with our backend as an LLM provider.

POST /v1/chat/completions — OpenAI chat completions format
GET  /v1/models           — List available models
"""

import json
import time
import uuid
from typing import AsyncGenerator

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from config import get_settings
from agents.crew import AgenticRAGCrew
from memory.conversation import ConversationMemory

router = APIRouter()
logger = structlog.get_logger(__name__)
settings = get_settings()


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = Field(default="agentic-rag")
    messages: list[OpenAIMessage]
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int = 2048


@router.get("/models", summary="List available models (OpenAI format)")
async def list_models():
    """OpenWebUI calls this to discover available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": "agentic-rag",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "agentic-rag-platform",
                "permission": [],
                "root": "agentic-rag",
                "parent": None,
            }
        ],
    }


@router.post("/chat/completions", summary="OpenAI-compatible chat completions")
async def chat_completions(request: OpenAIChatRequest):
    """
    OpenAI-compatible endpoint. OpenWebUI sends requests here.
    Maps to our Agentic RAG pipeline internally.
    """
    # Extract session from messages (use a hash of the conversation for consistency)
    session_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(hash(str(request.messages[:3])))))

    # Get the last user message as the query
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(status_code=400, detail="No user message found")

    query = user_messages[-1].content
    history = [
        {"role": m.role, "content": m.content}
        for m in request.messages[:-1]  # All except last
    ]

    try:
        crew = AgenticRAGCrew()
        result = await crew.run(
            query=query,
            session_id=session_id,
            history=history,
        )

        # Save to memory
        memory = ConversationMemory(session_id=session_id)
        await memory.add_message(role="user", content=query)
        await memory.add_message(role="assistant", content=result["answer"])

        answer = result["answer"]

        # Append source citations to answer if available
        if result.get("sources"):
            sources_text = "\n\n**Sources:**\n"
            for i, src in enumerate(result["sources"][:5], 1):
                sources_text += f"{i}. {src.get('filename', 'Unknown')} (p.{src.get('page', '?')})\n"
            answer += sources_text

        if request.stream:
            return StreamingResponse(
                _openai_stream(answer, request.model),
                media_type="text/event-stream",
            )

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(query.split()),
                "completion_tokens": len(answer.split()),
                "total_tokens": len(query.split()) + len(answer.split()),
            },
        }

    except Exception as e:
        logger.error("OpenAI-compat chat failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


async def _openai_stream(answer: str, model: str) -> AsyncGenerator[str, None]:
    """Yield OpenAI-format SSE chunks."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    words = answer.split(" ")

    for i, word in enumerate(words):
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": word + (" " if i < len(words) - 1 else "")},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Final chunk
    final_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"
