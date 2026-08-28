"""
Test suite for the RAG pipeline components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestHybridRetriever:
    """Tests for the hybrid retriever."""

    @pytest.mark.asyncio
    async def test_retrieve_returns_list(self):
        """Retriever should return a list of dicts."""
        from rag.retriever import HybridRetriever

        mock_node = MagicMock()
        mock_node.node = None
        mock_node.get_content = MagicMock(return_value="Test chunk content")
        mock_node.text = "Test chunk content"
        mock_node.score = 0.85
        mock_node.metadata = {"filename": "test.pdf", "page": 1}
        mock_node.node_id = "test-id"

        with patch("rag.retriever.get_vector_index") as mock_index_fn:
            mock_index = MagicMock()
            mock_retriever = AsyncMock()
            mock_retriever.aretrieve = AsyncMock(return_value=[mock_node])
            mock_index.as_retriever.return_value = mock_retriever
            mock_index.docstore = None
            mock_index_fn.return_value = mock_index

            retriever = HybridRetriever(top_k=5)
            retriever._retriever = mock_retriever  # Bypass init

            results = await retriever.retrieve("What is the main topic?")

        assert isinstance(results, list)
        assert len(results) == 1
        assert results[0]["text"] == "Test chunk content"
        assert results[0]["score"] == 0.85


class TestLLMReranker:
    """Tests for the LLM reranker."""

    @pytest.mark.asyncio
    async def test_rerank_returns_top_n(self):
        """Reranker should return at most top_n results."""
        from rag.reranker import LLMReranker

        chunks = [
            {"text": f"Chunk {i}", "score": 0.5, "metadata": {}}
            for i in range(10)
        ]

        with patch("rag.reranker.Ollama") as mock_llm_cls, \
             patch("rag.reranker.PromptRegistry") as mock_registry_cls:
            mock_llm = MagicMock()
            mock_response = MagicMock()
            mock_response.text = "8"
            mock_llm.acomplete = AsyncMock(return_value=mock_response)
            mock_llm_cls.return_value = mock_llm

            mock_registry = MagicMock()
            mock_registry.get_prompt = AsyncMock(return_value="{query} {passage}")
            mock_registry_cls.return_value = mock_registry

            reranker = LLMReranker(top_n=3)
            results = await reranker.rerank("test query", chunks)

        assert len(results) <= 3

    @pytest.mark.asyncio
    async def test_rerank_empty_input(self):
        """Reranker should handle empty input gracefully."""
        from rag.reranker import LLMReranker

        with patch("rag.reranker.Ollama"), patch("rag.reranker.PromptRegistry"):
            reranker = LLMReranker(top_n=5)
            results = await reranker.rerank("test query", [])

        assert results == []

    @pytest.mark.asyncio
    async def test_rerank_fewer_than_top_n(self):
        """If fewer chunks than top_n, return all."""
        from rag.reranker import LLMReranker

        chunks = [{"text": "Only chunk", "score": 0.7, "metadata": {}}]

        with patch("rag.reranker.Ollama"), patch("rag.reranker.PromptRegistry"):
            reranker = LLMReranker(top_n=5)
            results = await reranker.rerank("test query", chunks)

        assert len(results) == 1


class TestRAGQueryEngine:
    """Integration tests for the full RAG query engine."""

    @pytest.mark.asyncio
    async def test_query_no_chunks_returns_friendly_message(self):
        """Should return a helpful message when no chunks are retrieved."""
        from rag.query_engine import RAGQueryEngine

        with patch("rag.query_engine.HybridRetriever") as mock_ret_cls, \
             patch("rag.query_engine.LLMReranker"), \
             patch("rag.query_engine.Ollama"), \
             patch("rag.query_engine.PromptRegistry"):

            mock_retriever = MagicMock()
            mock_retriever.retrieve = AsyncMock(return_value=[])
            mock_ret_cls.return_value = mock_retriever

            engine = RAGQueryEngine()
            result = await engine.query("What is X?")

        assert "couldn't find" in result["answer"].lower() or "knowledge base" in result["answer"].lower()
        assert result["sources"] == []
