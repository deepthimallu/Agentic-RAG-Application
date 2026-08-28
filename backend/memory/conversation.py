"""
Conversation Memory
Redis-backed sliding window memory for multi-turn conversations.
Provides context injection for follow-up questions.
"""

import json
from datetime import datetime, timezone
from typing import Any

import structlog
import redis.asyncio as aioredis

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

# In-memory fallback cache for when Redis is unavailable
_memory_cache: dict[str, list[dict[str, Any]]] = {}


class ConversationMemory:
    """
    Redis-backed conversation memory with sliding window.
    Falls back gracefully to process-level in-memory cache if Redis is unavailable.

    Features:
    - Stores last N messages per session
    - TTL-based automatic expiry (24 hours in Redis)
    - Async interface
    - Zero-downtime graceful fallback
    """

    WINDOW_SIZE = settings.conversation_window
    TTL_SECONDS = 86400  # 24 hours
    KEY_PREFIX = "conv:"

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.key = f"{self.KEY_PREFIX}{session_id}"
        self._redis: aioredis.Redis = None

    async def _get_client(self) -> aioredis.Redis:
        if self._redis is None:
            self._redis = aioredis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        return self._redis

    async def add_message(self, role: str, content: str, sources: list = None) -> None:
        """
        Add a message to the conversation history.

        Args:
            role: "user" | "assistant" | "system"
            content: Message text
            sources: Optional list of source citations (for assistant messages)
        """
        message = {
            "role": role,
            "content": content,
            "sources": sources or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # Update in-memory fallback cache
        if self.session_id not in _memory_cache:
            _memory_cache[self.session_id] = []
        _memory_cache[self.session_id].append(message)
        if len(_memory_cache[self.session_id]) > self.WINDOW_SIZE:
            _memory_cache[self.session_id] = _memory_cache[self.session_id][-self.WINDOW_SIZE:]

        # Attempt to persist to Redis
        try:
            r = await self._get_client()
            await r.rpush(self.key, json.dumps(message))
            await r.ltrim(self.key, -self.WINDOW_SIZE, -1)
            await r.expire(self.key, self.TTL_SECONDS)
        except Exception as e:
            logger.debug("Redis not available, stored in local memory fallback", session_id=self.session_id, error=str(e))

    async def get_history(self) -> list[dict[str, Any]]:
        """
        Retrieve conversation history for the session.

        Returns:
            List of message dicts (oldest first)
        """
        try:
            r = await self._get_client()
            raw_messages = await r.lrange(self.key, 0, -1)
            if raw_messages:
                messages = []
                for raw in raw_messages:
                    try:
                        messages.append(json.loads(raw))
                    except json.JSONDecodeError:
                        continue
                if messages:
                    return messages
        except Exception as e:
            logger.debug("Redis history read failed, using memory cache fallback", session_id=self.session_id, error=str(e))

        return list(_memory_cache.get(self.session_id, []))

    async def clear(self) -> None:
        """Clear all messages for this session."""
        _memory_cache.pop(self.session_id, None)
        try:
            r = await self._get_client()
            await r.delete(self.key)
            logger.info("Session cleared from Redis", session_id=self.session_id)
        except Exception as e:
            logger.debug("Failed to clear Redis session (cleared in memory)", session_id=self.session_id, error=str(e))

    async def get_context_string(self) -> str:
        """Format conversation history as a context string for prompt injection."""
        history = await self.get_history()
        if not history:
            return ""
        lines = []
        for msg in history:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._redis:
            try:
                await self._redis.aclose()
            except Exception:
                pass
