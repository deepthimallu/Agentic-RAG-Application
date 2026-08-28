"""
Ingestion Pipeline
Orchestrates: PDF parse → chunk → embed → store in PGVector
"""

import json
from typing import Any

import asyncpg
import structlog
from llama_index.core import Document
from llama_index.core.node_parser import SimpleNodeParser

from config import get_settings
from ingestion.docling_parser import DoclingParser
from ingestion.chunker import SemanticChunker
from rag.index import get_vector_index

logger = structlog.get_logger(__name__)
settings = get_settings()


class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Steps:
    1. Parse PDF with Docling (OCR, tables, structure)
    2. Chunk with SemanticChunker (structure-aware, with overlap)
    3. Create LlamaIndex Document objects
    4. Embed with Ollama nomic-embed-text
    5. Store in PGVector via LlamaIndex
    6. Record document metadata in PostgreSQL
    """

    def __init__(self):
        self.parser = DoclingParser()
        self.chunker = SemanticChunker()

    async def ingest(
        self,
        doc_id: str,
        file_path: str,
        filename: str,
    ) -> dict[str, Any]:
        """
        Full ingestion pipeline for a single PDF.

        Returns:
            dict with num_chunks, num_pages, and doc_id
        """
        logger.info("Starting ingestion pipeline", doc_id=doc_id, filename=filename)

        # 1. Register document in DB (status=pending)
        await self._register_document(doc_id, filename, file_path)

        try:
            # 2. Parse PDF with Docling
            logger.info("Step 1/4: Parsing PDF with Docling", doc_id=doc_id)
            parsed = self.parser.parse(file_path)
            num_pages = parsed["metadata"].get("num_pages", 0)

            # 3. Semantic chunking
            logger.info("Step 2/4: Semantic chunking", doc_id=doc_id, num_elements=len(parsed["elements"]))
            if parsed["elements"]:
                chunks = self.chunker.chunk_elements(
                    elements=parsed["elements"],
                    doc_id=doc_id,
                    filename=filename,
                )
            else:
                # Fallback: use full text if element extraction failed
                logger.warning("No elements extracted, falling back to full text chunking", doc_id=doc_id)
                chunks = self.chunker.chunk_text(
                    text=parsed["full_text"],
                    doc_id=doc_id,
                    filename=filename,
                )

            if not chunks:
                raise ValueError("No content could be extracted from the document")

            logger.info("Step 3/4: Creating LlamaIndex documents", doc_id=doc_id, num_chunks=len(chunks))

            # 4. Convert to LlamaIndex Documents
            llama_docs = []
            for chunk in chunks:
                llama_doc = Document(
                    text=chunk["text"],
                    metadata={
                        "doc_id": chunk["document_id"],
                        "chunk_id": chunk["chunk_id"],
                        "chunk_index": chunk["chunk_index"],
                        "filename": chunk["metadata"]["filename"],
                        "page": chunk["metadata"]["page"],
                        "section": chunk["metadata"]["section"],
                        "is_table": chunk["metadata"].get("is_table", False),
                        "token_count": chunk["metadata"].get("token_count", 0),
                    },
                    doc_id=chunk["chunk_id"],
                )
                llama_docs.append(llama_doc)

            # 5. Index (embed + store in PGVector)
            logger.info("Step 4/4: Embedding and storing in PGVector", doc_id=doc_id)
            index = await get_vector_index()
            for llama_doc in llama_docs:
                index.insert(llama_doc)

            # 6. Update document status in DB
            await self._update_document_status(
                doc_id=doc_id,
                status="ingested",
                num_chunks=len(chunks),
                num_pages=num_pages,
            )

            logger.info(
                "Ingestion pipeline complete",
                doc_id=doc_id,
                filename=filename,
                num_chunks=len(chunks),
                num_pages=num_pages,
            )

            return {
                "doc_id": doc_id,
                "num_chunks": len(chunks),
                "num_pages": num_pages,
            }

        except Exception as e:
            logger.error("Ingestion pipeline failed", doc_id=doc_id, error=str(e), exc_info=True)
            await self._update_document_status(
                doc_id=doc_id,
                status="failed",
                error_message=str(e),
            )
            raise

    async def _register_document(
        self, doc_id: str, filename: str, file_path: str
    ) -> None:
        """Insert a new document record with status=pending."""
        import os
        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        conn = await asyncpg.connect(settings.async_postgres_url.replace("+asyncpg", ""))
        try:
            await conn.execute(
                """
                INSERT INTO documents (id, filename, file_path, file_size_bytes, status)
                VALUES ($1, $2, $3, $4, 'pending')
                ON CONFLICT (id) DO NOTHING
                """,
                doc_id, filename, file_path, file_size,
            )
        finally:
            await conn.close()

    async def _update_document_status(
        self,
        doc_id: str,
        status: str,
        num_chunks: int = None,
        num_pages: int = None,
        error_message: str = None,
    ) -> None:
        """Update document status after ingestion attempt."""
        conn = await asyncpg.connect(settings.async_postgres_url.replace("+asyncpg", ""))
        try:
            await conn.execute(
                """
                UPDATE documents
                SET status = $1,
                    num_chunks = COALESCE($2, num_chunks),
                    num_pages = COALESCE($3, num_pages),
                    error_message = $4,
                    updated_at = NOW()
                WHERE id = $5
                """,
                status, num_chunks, num_pages, error_message, doc_id,
            )
        finally:
            await conn.close()
