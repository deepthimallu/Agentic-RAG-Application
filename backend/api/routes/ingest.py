"""
Ingestion API routes.
POST /api/ingest        — Upload a PDF file
POST /api/ingest/url    — Ingest from URL
GET  /api/ingest/docs   — List all documents
DELETE /api/ingest/{id} — Delete a document
"""

import os
import uuid
import time
from pathlib import Path

import aiofiles
import structlog
from fastapi import APIRouter, File, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse

from config import get_settings
from ingestion.pipeline import IngestionPipeline
from api.models.ingest import IngestResponse, IngestStatus, ListDocumentsResponse, DeleteDocumentResponse

router = APIRouter()
logger = structlog.get_logger(__name__)
settings = get_settings()


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest a PDF document into the knowledge base",
)
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to ingest"),
):
    """
    Upload and ingest a PDF document into the knowledge base.

    The pipeline:
    1. **Docling** parses the PDF (text, tables, images)
    2. **Semantic chunking** splits into overlapping chunks
    3. **nomic-embed-text** generates embeddings via Ollama
    4. **PGVector** stores vectors for retrieval
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {settings.max_file_size_mb} MB",
        )

    # Save uploaded file
    doc_id = str(uuid.uuid4())
    upload_dir = Path(settings.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / f"{doc_id}_{file.filename}"

    async with aiofiles.open(file_path, "wb") as f:
        await f.write(contents)

    logger.info("File saved, starting ingestion", doc_id=doc_id, filename=file.filename)

    # Run ingestion pipeline
    start = time.time()
    pipeline = IngestionPipeline()
    result = await pipeline.ingest(
        doc_id=doc_id,
        file_path=str(file_path),
        filename=file.filename,
    )
    elapsed_ms = (time.time() - start) * 1000

    logger.info(
        "Ingestion complete",
        doc_id=doc_id,
        num_chunks=result["num_chunks"],
        elapsed_ms=f"{elapsed_ms:.0f}ms",
    )

    return IngestResponse(
        document_id=doc_id,
        filename=file.filename,
        num_chunks=result["num_chunks"],
        num_pages=result.get("num_pages"),
        status="ingested",
        message=f"Successfully ingested {result['num_chunks']} chunks in {elapsed_ms:.0f}ms",
    )


@router.get(
    "/ingest/docs",
    response_model=ListDocumentsResponse,
    summary="List all ingested documents",
)
async def list_documents():
    """Return all documents in the knowledge base."""
    try:
        import asyncpg
        conn = await asyncpg.connect(
            settings.async_postgres_url.replace("+asyncpg", "")
        )
        rows = await conn.fetch(
            """
            SELECT id, filename, status, num_chunks, error_message, created_at
            FROM documents
            ORDER BY created_at DESC
            """
        )
        await conn.close()

        docs = [
            IngestStatus(
                document_id=str(r["id"]),
                filename=r["filename"],
                status=r["status"],
                num_chunks=r["num_chunks"],
                error=r["error_message"],
                created_at=r["created_at"].isoformat(),
            )
            for r in rows
        ]
        return ListDocumentsResponse(documents=docs, total=len(docs))
    except Exception as e:
        logger.error("Failed to list documents", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/ingest/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document from the knowledge base",
)
async def delete_document(document_id: str):
    """
    Permanently delete a document and all its chunks/embeddings.
    """
    try:
        import asyncpg
        conn = await asyncpg.connect(
            settings.async_postgres_url.replace("+asyncpg", "")
        )
        try:
            try:
                doc_uuid = uuid.UUID(document_id)
                result = await conn.execute(
                    "DELETE FROM documents WHERE id = $1", doc_uuid
                )
                try:
                    await conn.execute(
                        "DELETE FROM document_chunks WHERE document_id = $1", doc_uuid
                    )
                except Exception:
                    pass
            except ValueError:
                result = await conn.execute(
                    "DELETE FROM documents WHERE id::text = $1", document_id
                )
        finally:
            await conn.close()

        if result == "DELETE 0":
            raise HTTPException(status_code=404, detail="Document not found")

        return DeleteDocumentResponse(
            document_id=document_id,
            status="deleted",
            message="Document and all associated chunks deleted successfully",
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to delete document", doc_id=document_id, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
