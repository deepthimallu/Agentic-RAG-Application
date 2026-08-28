"""
API endpoint tests using FastAPI TestClient.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create test client with mocked dependencies."""
    mock_reg = MagicMock()
    mock_reg.initialize_prompts = AsyncMock()
    mock_reg.get_prompt = AsyncMock(return_value="test prompt")
    with patch("observability.phoenix_client.setup_phoenix_tracing"), \
         patch("rag.index.verify_db_connection", new_callable=AsyncMock), \
         patch("rag.index.get_vector_index", new_callable=AsyncMock), \
         patch("observability.prompt_registry.PromptRegistry", return_value=mock_reg):
        from main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


class TestRootEndpoint:
    """Tests for root / endpoint."""

    def test_root_returns_metadata(self, client):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert data["health"] == "/api/health"


class TestHealthEndpoint:
    """Tests for /api/health."""

    def test_health_check_returns_200_or_207(self, client):
        with patch("api.routes.health._check_postgres", new_callable=AsyncMock, return_value={"status": "healthy"}), \
             patch("api.routes.health._check_redis", new_callable=AsyncMock, return_value={"status": "healthy"}), \
             patch("api.routes.health._check_ollama", new_callable=AsyncMock, return_value={"status": "healthy", "models": []}), \
             patch("api.routes.health._check_phoenix", new_callable=AsyncMock, return_value={"status": "healthy"}):
            response = client.get("/api/health")
        assert response.status_code in (200, 207)
        data = response.json()
        assert "status" in data
        assert "services" in data

    def test_health_returns_degraded_when_service_down(self, client):
        with patch("api.routes.health._check_postgres", new_callable=AsyncMock, return_value={"status": "unhealthy", "error": "connection refused"}), \
             patch("api.routes.health._check_redis", new_callable=AsyncMock, return_value={"status": "healthy"}), \
             patch("api.routes.health._check_ollama", new_callable=AsyncMock, return_value={"status": "healthy"}), \
             patch("api.routes.health._check_phoenix", new_callable=AsyncMock, return_value={"status": "healthy"}):
            response = client.get("/api/health")
        data = response.json()
        assert data["status"] == "degraded"


class TestChatEndpoints:
    """Tests for /api/chat."""

    def test_chat_success(self, client):
        with patch("api.routes.chat.AgenticRAGCrew") as mock_crew_cls, \
             patch("api.routes.chat.ConversationMemory") as mock_mem_cls:
            mock_crew = MagicMock()
            mock_crew.run = AsyncMock(return_value={
                "answer": "This is a grounded answer with [Source 1].",
                "sources": [{
                    "document_id": "doc-1",
                    "filename": "test.pdf",
                    "page": 1,
                    "section": "Intro",
                    "text_snippet": "Snippet",
                    "relevance_score": 0.95,
                }],
                "agent_trace": {"routing": {"query_type": "factual"}},
            })
            mock_crew_cls.return_value = mock_crew

            mock_mem = MagicMock()
            mock_mem.get_history = AsyncMock(return_value=[])
            mock_mem.add_message = AsyncMock()
            mock_mem_cls.return_value = mock_mem

            response = client.post(
                "/api/chat",
                json={
                    "message": "What is in this document?",
                    "session_id": "test-session",
                    "history": [{"role": "user", "content": "Previous question"}],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert len(data["sources"]) == 1
        assert data["session_id"] == "test-session"

    def test_chat_streaming(self, client):
        with patch("api.routes.chat.AgenticRAGCrew") as mock_crew_cls, \
             patch("api.routes.chat.ConversationMemory") as mock_mem_cls:
            mock_crew = MagicMock()
            mock_crew.run = AsyncMock(return_value={
                "answer": "Streaming test answer",
                "sources": [],
                "agent_trace": {},
            })
            mock_crew_cls.return_value = mock_crew

            mock_mem = MagicMock()
            mock_mem.get_history = AsyncMock(return_value=[])
            mock_mem.add_message = AsyncMock()
            mock_mem_cls.return_value = mock_mem

            response = client.post(
                "/api/chat",
                json={
                    "message": "Stream this answer",
                    "session_id": "test-session-stream",
                    "stream": True,
                },
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        content = response.text
        assert "[DONE]" in content

    def test_clear_session(self, client):
        with patch("api.routes.chat.ConversationMemory") as mock_mem_cls:
            mock_mem = MagicMock()
            mock_mem.clear = AsyncMock()
            mock_mem_cls.return_value = mock_mem

            response = client.delete("/api/chat/test-session-123")
        assert response.status_code == 200
        assert response.json()["status"] == "cleared"


class TestOpenAICompatEndpoints:
    """Tests for /v1 OpenAI-compatible endpoints."""

    def test_list_models(self, client):
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert data["object"] == "list"
        assert len(data["data"]) > 0
        assert data["data"][0]["id"] == "agentic-rag"

    def test_chat_completions_no_user_message(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "agentic-rag",
                "messages": [{"role": "system", "content": "You are helpful."}],
            },
        )
        assert response.status_code == 400

    def test_chat_completions_success(self, client):
        with patch("api.routes.openai_compat.AgenticRAGCrew") as mock_crew_cls, \
             patch("api.routes.openai_compat.ConversationMemory") as mock_mem_cls:
            mock_crew = MagicMock()
            mock_crew.run = AsyncMock(return_value={
                "answer": "This is a test answer.",
                "sources": [],
                "agent_trace": {},
            })
            mock_crew_cls.return_value = mock_crew

            mock_mem = MagicMock()
            mock_mem.add_message = AsyncMock()
            mock_mem_cls.return_value = mock_mem

            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "agentic-rag",
                    "messages": [{"role": "user", "content": "What is this document about?"}],
                },
            )
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert data["choices"][0]["message"]["role"] == "assistant"


class TestIngestEndpoints:
    """Tests for /api/ingest."""

    def test_ingest_non_pdf_returns_400(self, client):
        response = client.post(
            "/api/ingest",
            files={"file": ("test.txt", b"Hello World", "text/plain")},
        )
        assert response.status_code == 400

    def test_ingest_pdf_success(self, client):
        mock_pdf = b"%PDF-1.4 test content"

        with patch("api.routes.ingest.IngestionPipeline") as mock_pipeline_cls:
            mock_pipeline = MagicMock()
            mock_pipeline.ingest = AsyncMock(return_value={
                "num_chunks": 10,
                "num_pages": 2,
                "doc_id": "test-id",
            })
            mock_pipeline_cls.return_value = mock_pipeline

            response = client.post(
                "/api/ingest",
                files={"file": ("test.pdf", mock_pdf, "application/pdf")},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["num_chunks"] == 10
        assert data["filename"] == "test.pdf"
        assert data["status"] == "ingested"


class TestEvaluationEndpoints:
    """Tests for /api/evaluate."""

    def test_evaluate_single(self, client):
        with patch("api.routes.evaluation.RAGAsEvaluator") as mock_eval_cls:
            mock_eval = MagicMock()
            mock_eval.evaluate_single = AsyncMock(return_value={
                "question": "What is RAG?",
                "faithfulness": 0.95,
                "answer_relevancy": 0.92,
                "context_precision": 0.90,
                "context_recall": 0.88,
                "overall_score": 0.92,
                "details": {},
            })
            mock_eval_cls.return_value = mock_eval

            response = client.post(
                "/api/evaluate",
                json={
                    "question": "What is RAG?",
                    "answer": "RAG stands for Retrieval-Augmented Generation.",
                    "contexts": ["RAG combines retrieval with generation."],
                    "ground_truth": "RAG is retrieval augmented generation.",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["faithfulness"] == 0.95
        assert data["overall_score"] == 0.92
