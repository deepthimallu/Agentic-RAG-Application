"""
Chat API routes.
POST /api/chat — Main conversational RAG endpoint (supports streaming)
"""

import json
import time
from typing import AsyncGenerator

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from config import get_settings
from api.models.chat import ChatRequest, ChatResponse, StreamChunk
from agents.crew import AgenticRAGCrew
from memory.conversation import ConversationMemory

router = APIRouter()
logger = structlog.get_logger(__name__)
settings = get_settings()


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat with the document knowledge base",
)
async def chat(request: ChatRequest):
    """
    Send a message and receive a RAG-powered response.

    The Agentic RAG pipeline:
    1. **RouterAgent** classifies the query type
    2. **RetrieverAgent** fetches relevant chunks (hybrid vector + BM25)
    3. **RerankerAgent** re-ranks chunks by relevance
    4. **SynthesizerAgent** generates a grounded, cited answer
    5. **CitationAgent** validates and formats source citations

    All steps are traced via Arize Phoenix.
    """
    start = time.time()
    logger.info("Chat request received", session_id=request.session_id, query=request.message[:100])

    try:
        # Load conversation history from memory
        memory = ConversationMemory(session_id=request.session_id)
        history = await memory.get_history()

        # Add current request history if provided
        if request.history:
            req_history = [{"role": m.role, "content": m.content} for m in request.history]
            combined_history = req_history + history
        else:
            combined_history = history

        # Run multi-agent RAG pipeline
        crew = AgenticRAGCrew()
        result = await crew.run(
            query=request.message,
            session_id=request.session_id,
            history=combined_history,
        )

        # Save exchange to memory
        await memory.add_message(role="user", content=request.message)
        await memory.add_message(role="assistant", content=result["answer"])

        elapsed_ms = (time.time() - start) * 1000
        logger.info(
            "Chat response generated",
            session_id=request.session_id,
            num_sources=len(result.get("sources", [])),
            elapsed_ms=f"{elapsed_ms:.0f}ms",
        )

        if request.stream:
            return StreamingResponse(
                _stream_response(result, request.session_id),
                media_type="text/event-stream",
            )

        return ChatResponse(
            answer=result["answer"],
            session_id=request.session_id,
            sources=result.get("sources", []),
            agent_trace=result.get("agent_trace", {}),
            latency_ms=elapsed_ms,
        )

    except Exception as e:
        logger.error("Chat pipeline failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat pipeline error: {str(e)}")


async def _stream_response(result: dict, session_id: str) -> AsyncGenerator[str, None]:
    """Stream the answer token by token as SSE."""
    answer = result["answer"]
    words = answer.split(" ")

    for i, word in enumerate(words):
        chunk = StreamChunk(
            content=word + (" " if i < len(words) - 1 else ""),
            done=False,
        )
        yield f"data: {chunk.model_dump_json()}\n\n"

    # Final chunk with sources
    final_chunk = StreamChunk(
        content="",
        done=True,
        sources=result.get("sources", []),
    )
    yield f"data: {final_chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"


@router.delete(
    "/chat/{session_id}",
    summary="Clear conversation memory for a session",
)
async def clear_session(session_id: str):
    """Clear all conversation history for the given session."""
    memory = ConversationMemory(session_id=session_id)
    await memory.clear()
    return {"session_id": session_id, "status": "cleared"}
