"""
Test suite for the ingestion pipeline.
"""

import os
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ingestion.chunker import SemanticChunker
from ingestion.pipeline import IngestionPipeline


class TestSemanticChunker:
    """Unit tests for the semantic chunker."""

    def setup_method(self):
        self.chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)

    def test_basic_chunking(self):
        elements = [
            {"text": "This is the first paragraph with some content." * 3, "page": 1, "section": "Introduction", "is_table": False, "is_heading": False, "type": "Text"},
            {"text": "This is the second paragraph with more content." * 3, "page": 1, "section": "Introduction", "is_table": False, "is_heading": False, "type": "Text"},
        ]
        doc_id = str(uuid.uuid4())
        chunks = self.chunker.chunk_elements(elements, doc_id=doc_id, filename="test.pdf")
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "metadata" in chunk
            assert chunk["metadata"]["document_id"] == doc_id
            assert chunk["metadata"]["filename"] == "test.pdf"

    def test_table_kept_as_single_chunk(self):
        elements = [
            {"text": "| Col1 | Col2 |\n|------|------|\n| A    | B    |", "page": 1, "section": "Data", "is_table": True, "is_heading": False, "type": "Table"},
        ]
        doc_id = str(uuid.uuid4())
        chunks = self.chunker.chunk_elements(elements, doc_id=doc_id, filename="test.pdf")
        assert len(chunks) == 1
        assert chunks[0]["metadata"]["is_table"] is True

    def test_metadata_preserved(self):
        elements = [
            {"text": "Short text.", "page": 5, "section": "Results", "is_table": False, "is_heading": False, "type": "Text"},
        ]
        doc_id = str(uuid.uuid4())
        chunks = self.chunker.chunk_elements(elements, doc_id=doc_id, filename="report.pdf")
        assert chunks[0]["metadata"]["page"] == 5
        assert chunks[0]["metadata"]["section"] == "Results"
        assert chunks[0]["metadata"]["filename"] == "report.pdf"

    def test_empty_elements_returns_empty(self):
        chunks = self.chunker.chunk_elements([], doc_id="test", filename="test.pdf")
        assert chunks == []

    def test_chunk_text_fallback(self):
        text = "This is a test sentence. " * 50
        chunks = self.chunker.chunk_text(text, doc_id="test", filename="test.pdf")
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk["metadata"]["document_id"] == "test"

    def test_heading_updates_section(self):
        elements = [
            {"text": "Chapter 1", "page": 1, "section": "Introduction", "is_table": False, "is_heading": True, "type": "Heading"},
            {"text": "Some chapter content here.", "page": 1, "section": "Introduction", "is_table": False, "is_heading": False, "type": "Text"},
        ]
        doc_id = str(uuid.uuid4())
        chunks = self.chunker.chunk_elements(elements, doc_id=doc_id, filename="test.pdf")
        # Content chunk should have the updated section
        content_chunks = [c for c in chunks if "Some chapter content" in c["text"]]
        if content_chunks:
            assert content_chunks[0]["metadata"]["section"] == "Chapter 1"

    def test_long_element_gets_split(self):
        # Single element that exceeds chunk_size
        long_text = "This is a sentence. " * 100  # ~400 tokens
        elements = [
            {"text": long_text, "page": 1, "section": "Body", "is_table": False, "is_heading": False, "type": "Text"},
        ]
        chunks = self.chunker.chunk_elements(elements, doc_id="test", filename="test.pdf")
        assert len(chunks) > 1  # Should be split
