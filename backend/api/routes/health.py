import asyncio
from datetime import datetime, timezone

import httpx
import structlog
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from config import get_settings

router = APIRouter()
logger = structlog.get_logger(__name__)
settings = get_settings()


async def _check_postgres() -> dict:
    try:
        import asyncpg
        conn = await asyncpg.connect(settings.async_postgres_url.replace("+asyncpg", ""))
        await conn.execute("SELECT 1")
        await conn.close()
        return {"status": "healthy"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


async def _check_redis() -> dict:
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(settings.redis_url)
        await r.ping()
        await r.aclose()
        return {"status": "healthy"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


async def _check_ollama() -> dict:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                return {"status": "healthy", "models": models}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


async def _check_phoenix() -> dict:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"http://{settings.phoenix_host}:{settings.phoenix_port}/healthz")
            if resp.status_code == 200:
                return {"status": "healthy"}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


@router.get("/health", summary="Health check for all services")
async def health_check():
    """
    Returns health status of all downstream services:
    - PostgreSQL + pgvector
    - Redis
    - Ollama (LLM provider)
    - Arize Phoenix (tracing)
    """
    checks = await asyncio.gather(
        _check_postgres(),
        _check_redis(),
        _check_ollama(),
        _check_phoenix(),
        return_exceptions=True,
    )

    postgres_status, redis_status, ollama_status, phoenix_status = [
        c if isinstance(c, dict) else {"status": "unhealthy", "error": str(c)}
        for c in checks
    ]

    all_healthy = all(
        s.get("status") == "healthy"
        for s in [postgres_status, redis_status, ollama_status, phoenix_status]
    )

    payload = {
        "status": "healthy" if all_healthy else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": {
            "postgres": postgres_status,
            "redis": redis_status,
            "ollama": ollama_status,
            "phoenix": phoenix_status,
        },
    }
    status_code = 200 if all_healthy else 207
    return JSONResponse(content=payload, status_code=status_code)
