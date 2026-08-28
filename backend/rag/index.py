"""
LlamaIndex + PGVector Index Setup
Manages the vector store connection and index lifecycle.
"""

import asyncpg
import structlog
from llama_index.core import VectorStoreIndex, StorageContext, Settings as LlamaSettings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.postgres import PGVectorStore

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

# Singleton index instance
_index: VectorStoreIndex = None


def _configure_llama_settings():
    """Configure LlamaIndex global settings to use Ollama."""
    LlamaSettings.llm = Ollama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        request_timeout=120.0,
        temperature=0.1,
        context_window=4096,
    )

    LlamaSettings.embed_model = OllamaEmbedding(
        model_name=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
        request_timeout=60.0,
    )

    LlamaSettings.chunk_size = settings.chunk_size
    LlamaSettings.chunk_overlap = settings.chunk_overlap

    logger.info(
        "LlamaIndex configured",
        llm=settings.ollama_llm_model,
        embed_model=settings.ollama_embed_model,
    )


def _create_vector_store() -> PGVectorStore:
    """Create a PGVectorStore instance."""
    return PGVectorStore.from_params(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
        table_name="llama_index_embeddings",
        embed_dim=settings.embed_dim,
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )


async def get_vector_index() -> VectorStoreIndex:
    """
    Get or create the singleton vector index.
    Thread-safe via module-level singleton pattern.
    """
    global _index

    if _index is not None:
        return _index

    logger.info("Initializing LlamaIndex vector index")
    _configure_llama_settings()

    vector_store = _create_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    _index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )

    logger.info("LlamaIndex vector index initialized with PGVector backend")
    return _index


async def verify_db_connection() -> bool:
    """Verify database connectivity and pgvector availability."""
    try:
        conn = await asyncpg.connect(
            settings.async_postgres_url.replace("+asyncpg", "")
        )
        # Check pgvector extension
        result = await conn.fetchval(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        )
        await conn.close()
        if not result:
            raise RuntimeError("pgvector extension is not enabled. Run: CREATE EXTENSION vector;")
        return True
    except Exception as e:
        logger.error("Database connection failed", error=str(e))
        raise
