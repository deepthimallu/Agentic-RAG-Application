"""
Evaluation Benchmark Integration Tests
=======================================
Validates the RAGAs evaluation endpoint & batch pipeline against the
25-question golden benchmark dataset from scripts/evaluate_dataset.py.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


# ── Reusable test client fixture ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Create module-scoped test client with mocked infrastructure."""
    mock_reg = MagicMock()
    mock_reg.initialize_prompts = AsyncMock()
    mock_reg.get_prompt = AsyncMock(return_value="test prompt")
    with patch("observability.phoenix_client.setup_phoenix_tracing"), \
         patch("rag.index.verify_db_connection", new_callable=AsyncMock), \
         patch("rag.index.get_vector_index", new_callable=AsyncMock), \
         patch("observability.prompt_registry.PromptRegistry", return_value=mock_reg):
        from main import app
        from fastapi.testclient import TestClient
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ── 25-Question Benchmark Dataset ─────────────────────────────────────────────

BENCHMARK_QA_PAIRS = [
    ("Q01", "What is the fundamental difference between parametric and non-parametric memory in a RAG system?",
     "Parametric memory is stored in LLM weights; non-parametric is an external retrievable vector index.",
     ["Parametric memory refers to information encoded in LLM weights during pre-training.", "Non-parametric memory is the external PGVector index updated without retraining."],
     "Parametric memory is knowledge in model weights; non-parametric is an external vector store updated independently."),

    ("Q02", "What REST endpoint ingests a new PDF into the knowledge base?",
     "POST /api/ingest with multipart/form-data.",
     ["POST /api/ingest accepts PDF files via multipart form upload."],
     "POST /api/ingest"),

    ("Q03", "Describe the complete data flow from user query to cited answer.",
     "Query → Router → Hybrid Retrieval → RRF → Reranker → Synthesizer → Citation Validator → SSE response.",
     ["Router agent classifies intent.", "HybridRetriever runs PGVector + BM25.", "RRF fuses results.", "Synthesizer generates answer.", "Citation Validator verifies sources."],
     "Query enters FastAPI, Router classifies, Retriever fetches hybrid chunks, RRF merges, LLM reranks, Synthesizer generates, Citation Validator checks, SSE streams back."),

    ("Q04", "How does Docling extract table structure from complex multi-column PDFs?",
     "TableFormer model reconstructs table topology preserving merged cells and spanning headers.",
     ["Docling uses TableFormer for table topology reconstruction.", "Tables are emitted as Markdown and kept atomic in chunking."],
     "Docling uses the TableFormer deep-learning model to preserve cell merging and column hierarchy."),

    ("Q05", "What file formats can be ingested? Is DOCX supported?",
     "Currently only PDF. DOCX is not accepted and returns HTTP 400.",
     ["The ingest endpoint validates Content-Type and rejects non-PDF files with 400."],
     "Only PDF is supported; non-PDF returns HTTP 400."),

    ("Q06", "How does SemanticChunker decide when to split, and how does it handle tables?",
     "Sliding 512-token window with 64-token overlap; tables always become standalone chunks.",
     ["SemanticChunker uses a sliding token window.", "Tables and headings flush the current buffer and become standalone chunks."],
     "Chunks split at 512 tokens with 64-token overlap. Tables always become standalone atomic chunks."),

    ("Q07", "What HNSW index parameters are used in PGVector?",
     "m=16, ef_construction=64, ef_search=40, cosine distance, O(log N) search.",
     ["HNSW index: m=16, ef_construction=64, ef_search=40, vector_cosine_ops."],
     "m=16, ef_construction=64, ef_search=40, vector_cosine_ops, enabling O(log N) approximate search."),

    ("Q08", "What embedding model generates document vectors and what is their dimension?",
     "Ollama nomic-embed-text, 768-dimensional vectors.",
     ["nomic-embed-text produces 768-dimensional dense embeddings via Ollama."],
     "nomic-embed-text from Ollama, 768 dimensions."),

    ("Q09", "Why is hybrid retrieval (dense + BM25 + RRF) superior to pure dense search?",
     "Dense handles semantics, BM25 handles exact keywords; RRF fuses both maximizing Precision and Recall.",
     ["Dense vectors capture semantic similarity.", "BM25 handles exact keyword matches.", "RRF merges ranked lists parameter-free."],
     "Hybrid retrieval combines semantic and exact-match strengths; RRF fusion improves both Precision@K and Recall@K."),

    ("Q10", "How many agents are in the CrewAI pipeline and what does each do?",
     "4 agents: Router, Retriever, Synthesizer, Citation Validator.",
     ["Router classifies intent.", "Retriever executes hybrid retrieval.", "Synthesizer generates answers.", "Citation Validator verifies sources."],
     "4 agents: (1) Router Agent, (2) Retriever Agent, (3) Synthesizer Agent, (4) Citation Validator Agent."),

    ("Q11", "How does the Router Agent detect out-of-scope queries?",
     "Classifies intent as out_of_scope; Synthesizer returns a no-information message without hallucinating.",
     ["Router classifies queries into factual, analytical, conversational, out_of_scope."],
     "Router Agent classifies intent; out_of_scope triggers a safe no-answer response."),

    ("Q12", "Why is CrewAI kickoff() wrapped in asyncio.to_thread()?",
     "kickoff() is synchronous and blocks the event loop; to_thread() offloads it to a threadpool.",
     ["CrewAI kickoff() is a blocking synchronous call.", "asyncio.to_thread() offloads to thread executor."],
     "Prevents blocking FastAPI's async event loop; enables concurrent request handling."),

    ("Q13", "What is cross-encoder reranking and why is it performed after retrieval?",
     "LLM scores (query, passage) pairs jointly for precise relevance; applied to top-K to filter false positives.",
     ["Cross-encoder reranking evaluates query-passage pairs jointly.", "Applied post-retrieval to top-K candidates."],
     "Cross-encoder reranking jointly evaluates query-passage pairs for precise relevance filtering."),

    ("Q14", "What is the default top-K for retrieval and how many are kept after reranking?",
     "Top-20 retrieved, top-5 kept after reranking for synthesis.",
     ["Default retrieval top-K is 20.", "After reranking, top 5 are passed to Synthesizer."],
     "Retrieval top-K = 20; after LLM reranking, top-5 are used for synthesis."),

    ("Q15", "How does Arize Phoenix capture inference traces and on which port?",
     "OpenTelemetry OpenInference spans via OTLP gRPC on port 4317; UI on port 6006.",
     ["Phoenix receives OTLP gRPC on port 4317.", "UI is available on port 6006."],
     "OTLP gRPC on port 4317; Phoenix UI on port 6006."),

    ("Q16", "How can prompts be hot-reloaded in production without redeploying?",
     "Update prompts in Phoenix PromptOps registry; PromptRegistry.get_prompt() fetches latest on next query.",
     ["Prompts are registered in Phoenix PromptOps.", "PromptRegistry fetches latest with 1-second timeout fallback."],
     "Update via Phoenix PromptOps API; backend fetches on next inference call without redeploy."),

    ("Q17", "What are the four RAGAs metrics and their composite weights?",
     "Faithfulness (35%), Answer Relevancy (30%), Context Precision (20%), Context Recall (15%).",
     ["RAGAs metrics: Faithfulness 35%, Answer Relevancy 30%, Context Precision 20%, Context Recall 15%."],
     "F×0.35 + AR×0.30 + CP×0.20 + CR×0.15."),

    ("Q18", "How is Faithfulness measured and what score indicates zero hallucination?",
     "Fraction of answer claims verifiable from retrieved contexts; 1.0 = fully grounded.",
     ["Faithfulness = claims supported by context / total claims.", "Score of 1.0 means no hallucination."],
     "Faithfulness = verifiable claims / total claims; 1.0 indicates fully grounded answer."),

    ("Q19", "What happens to conversation memory if Redis is unavailable?",
     "Falls back to in-memory _memory_cache sliding window of 20 messages; zero downtime.",
     ["ConversationMemory falls back to process-level in-memory dictionary.", "Sliding window of last 20 messages."],
     "In-memory sliding window cache (_memory_cache) ensures zero-downtime memory fallback."),

    ("Q20", "How does a user clear their conversation history?",
     "Send DELETE /api/chat/{session_id} or start a new session with a fresh session_id.",
     ["DELETE /api/chat/{session_id} clears Redis or in-memory session."],
     "DELETE /api/chat/{session_id} resets the conversation."),

    ("Q21", "What single command starts the entire platform?",
     "docker compose up -d",
     ["docker compose up -d starts all services: PostgreSQL, Redis, Ollama, Phoenix, Backend, OpenWebUI."],
     "docker compose up -d"),

    ("Q22", "On which ports do OpenWebUI, FastAPI, and Arize Phoenix run?",
     "OpenWebUI: 3000, FastAPI: 8000, Arize Phoenix UI: 6006, OTLP gRPC: 4317.",
     ["OpenWebUI port 3000, FastAPI port 8000, Phoenix port 6006 UI / 4317 gRPC."],
     "3000 (OpenWebUI), 8000 (FastAPI/Swagger), 6006 (Phoenix UI), 4317 (OTLP gRPC)."),

    ("Q23", "What does the system return when asked 'What is the recipe for chocolate lava cake?'",
     "Router classifies as out_of_scope; returns: knowledge base does not contain this information.",
     ["Router classifies out_of_scope queries.", "Synthesizer returns a no-answer message without hallucinating."],
     "out_of_scope response: 'I could not find relevant information in the knowledge base.'"),

    ("Q24", "How does Citation Validator handle a [Source 3] citation when only 2 chunks were retrieved?",
     "Removes [Source 3] from answer and References; only valid citation indices kept.",
     ["Citation Validator checks all [Source N] tags against actual retrieved chunk list.", "Invalid citations are removed."],
     "Invalid citation indices are stripped from the answer and References section."),

    ("Q25", "How does OpenWebUI connect to this FastAPI backend as an OpenAI-compatible endpoint?",
     "OPENAI_API_BASE_URL=http://backend:8000/v1; backend exposes /v1/models and /v1/chat/completions.",
     ["OpenWebUI uses OPENAI_API_BASE_URL pointing to the FastAPI /v1 prefix.", "/v1/chat/completions follows OpenAI schema."],
     "Set OPENAI_API_BASE_URL=http://backend:8000/v1; backend is OpenAI API-compatible."),
]


# ── Benchmark tests ────────────────────────────────────────────────────────────

class TestEvaluationBenchmark:
    """RAGAs evaluation API tests for all 25 benchmark questions."""

    @pytest.mark.parametrize("q_id,question,answer,contexts,ground_truth", BENCHMARK_QA_PAIRS)
    def test_evaluate_single_qa(self, client, q_id, question, answer, contexts, ground_truth):
        """Each of the 25 benchmark questions must return a valid evaluation response."""
        with patch("evaluation.ragas_evaluator.RAGAsEvaluator.evaluate_single", new_callable=AsyncMock) as mock_eval:
            mock_eval.return_value = {
                "question": question,
                "faithfulness": 0.93,
                "answer_relevancy": 0.91,
                "context_precision": 0.89,
                "context_recall": 0.87,
                "overall_score": 0.913,
                "details": {},
            }
            payload = {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
            resp = client.post("/api/evaluate", json=payload)
            assert resp.status_code == 200, f"[{q_id}] Expected 200, got {resp.status_code}"
            data = resp.json()
            # Must contain all four core metrics
            for metric in ("faithfulness", "answer_relevancy", "context_precision", "overall_score"):
                assert metric in data, f"[{q_id}] Missing metric: {metric}"
            # Score must be in valid range
            assert 0.0 <= data["overall_score"] <= 1.0, f"[{q_id}] overall_score out of range"

    def test_batch_evaluate_all_25(self, client):
        """Batch endpoint must handle all 25 questions in a single call."""
        full_results = [
            {
                "question": q,
                "faithfulness": 0.93,
                "answer_relevancy": 0.91,
                "context_precision": 0.89,
                "context_recall": 0.87,
                "overall_score": 0.913,
                "details": {},
            }
            for _, q, _, _, _ in BENCHMARK_QA_PAIRS
        ]
        with patch("evaluation.ragas_evaluator.RAGAsEvaluator.evaluate_batch", new_callable=AsyncMock) as mock_batch:
            mock_batch.return_value = {
                "results": full_results,
                "aggregate": {
                    "faithfulness": 0.93,
                    "answer_relevancy": 0.91,
                    "context_precision": 0.89,
                    "context_recall": 0.87,
                    "overall_score": 0.913,
                },
            }
            samples = [
                {"question": q, "answer": a, "contexts": c, "ground_truth": gt}
                for _, q, a, c, gt in BENCHMARK_QA_PAIRS
            ]
            resp = client.post("/api/evaluate/batch", json={"samples": samples})
            assert resp.status_code == 200, f"Batch eval returned {resp.status_code}: {resp.text[:300]}"
            data = resp.json()
            assert "results" in data, "Missing 'results' in batch response"
            assert "aggregate" in data, "Missing 'aggregate' in batch response"
            assert len(data["results"]) == 25, f"Expected 25 results, got {len(data['results'])}"
            assert "overall_score" in data["aggregate"]
