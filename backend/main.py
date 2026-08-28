"""
Agentic RAG Backend — FastAPI Application Entry Point
"""

import logging
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from observability.phoenix_client import setup_phoenix_tracing
from api.routes import chat, ingest, evaluation, health, openai_compat

settings = get_settings()

# ── Structured logging setup ─────────────────────────────
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer() if settings.app_env == "development" else structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)
logger = structlog.get_logger(__name__)


# ── Application lifespan ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle management."""
    logger.info("Starting Agentic RAG Backend", version=settings.app_version, env=settings.app_env)

    # 1. Setup Arize Phoenix tracing FIRST (before any LLM calls)
    try:
        setup_phoenix_tracing()
        logger.info("Arize Phoenix tracing initialized")
    except Exception as e:
        logger.warning("Phoenix tracing setup failed — continuing without tracing", error=str(e))

    # 2. Verify DB connection
    try:
        from rag.index import verify_db_connection
        await verify_db_connection()
        logger.info("PostgreSQL + pgvector connection verified")
    except Exception as e:
        if settings.app_env == "production":
            logger.error("Database connection failed in production", error=str(e))
            raise
        else:
            logger.warning("Database connection failed in development mode — continuing with degraded services", error=str(e))

    # 3. Initialize LlamaIndex index (create tables if not exist)
    try:
        from rag.index import get_vector_index
        await get_vector_index()
        logger.info("LlamaIndex vector index ready")
    except Exception as e:
        logger.warning("Vector index init warning", error=str(e))

    # 4. Ensure data directory exists
    import os
    os.makedirs(settings.data_dir, exist_ok=True)
    os.makedirs(f"{settings.data_dir}/uploads", exist_ok=True)
    os.makedirs(f"{settings.data_dir}/processed", exist_ok=True)

    # 5. Register prompts in Phoenix PromptOps
    try:
        from observability.prompt_registry import PromptRegistry
        registry = PromptRegistry()
        await registry.initialize_prompts()
        logger.info("Prompts registered in Arize Phoenix PromptOps")
    except Exception as e:
        logger.warning("Prompt registry init warning", error=str(e))

    logger.info("🚀 Agentic RAG Backend is ready!", url="http://localhost:8000")
    yield

    # Shutdown
    logger.info("Shutting down Agentic RAG Backend")


# ── FastAPI application ───────────────────────────────────
app = FastAPI(
    title="Agentic RAG Platform",
    description="""
## Agentic RAG Document Search Platform

A production-grade Retrieval-Augmented Generation system with:
- **Multi-agent orchestration** via Crew.AI
- **Hybrid retrieval** (Vector + BM25) with LLM re-ranking
- **Full observability** via Arize Phoenix
- **RAGAs evaluation** pipeline
- **OpenWebUI** compatible API

### Quick Start
1. Upload documents via `POST /api/ingest`
2. Query via `POST /api/chat`
3. Evaluate via `POST /api/evaluate`
4. View traces at [http://localhost:6006](http://localhost:6006)
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ── CORS middleware ───────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ──────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled exception", path=str(request.url), error=str(exc), exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ── Register API routes ───────────────────────────────────
app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(ingest.router, prefix="/api", tags=["Ingestion"])
app.include_router(chat.router, prefix="/api", tags=["Chat"])
app.include_router(evaluation.router, prefix="/api", tags=["Evaluation"])

# OpenWebUI / OpenAI-compatible endpoints
app.include_router(openai_compat.router, prefix="/v1", tags=["OpenAI Compatible"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Agentic RAG Platform",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
