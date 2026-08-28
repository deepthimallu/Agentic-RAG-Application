"""Pydantic models for ingestion request/response."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_pages: Optional[int] = None
    status: str = "ingested"
    message: str = "Document ingested successfully"


class IngestStatus(BaseModel):
    document_id: str
    filename: str
    status: str  # pending | ingested | failed
    num_chunks: Optional[int] = None
    error: Optional[str] = None
    created_at: str


class ListDocumentsResponse(BaseModel):
    documents: list[IngestStatus]
    total: int


class DeleteDocumentResponse(BaseModel):
    document_id: str
    status: str = "deleted"
    message: str
