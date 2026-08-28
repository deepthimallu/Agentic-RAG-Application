# API Reference

Complete REST API documentation for the Agentic RAG Platform.

> **Interactive docs**: http://localhost:8000/docs (Swagger UI) | http://localhost:8000/redoc

---

## Base URL

```
http://localhost:8000
```

---

## Authentication

No authentication required in development. For production, add an API key middleware to `main.py`.

---

## Endpoints

### Health

#### `GET /api/health`

Check the health of all downstream services.

**Response 200 (all healthy)**
```json
{
  "status": "healthy",
  "timestamp": "2024-01-01T12:00:00.000Z",
  "services": {
    "postgres": {"status": "healthy"},
    "redis": {"status": "healthy"},
    "ollama": {"status": "healthy", "models": ["llama3.2:3b", "nomic-embed-text"]},
    "phoenix": {"status": "healthy"}
  }
}
```

**Response 207 (degraded)**
```json
{
  "status": "degraded",
  "services": {
    "postgres": {"status": "unhealthy", "error": "connection refused"},
    ...
  }
}
```

---

### Ingestion

#### `POST /api/ingest`

Ingest a PDF document into the knowledge base.

**Request**: `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | `File` | ✅ | PDF file (max 100 MB) |

**Response 200**
```json
{
  "document_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "report.pdf",
  "num_chunks": 47,
  "num_pages": 12,
  "status": "ingested",
  "message": "Successfully ingested 47 chunks in 8423ms"
}
```

**Error Responses**
- `400`: Non-PDF file uploaded
- `413`: File exceeds 100 MB limit
- `500`: Ingestion pipeline error

---

#### `GET /api/ingest/docs`

List all ingested documents.

**Response 200**
```json
{
  "documents": [
    {
      "document_id": "550e8400-...",
      "filename": "report.pdf",
      "status": "ingested",
      "num_chunks": 47,
      "error": null,
      "created_at": "2024-01-01T12:00:00+00:00"
    }
  ],
  "total": 1
}
```

---

#### `DELETE /api/ingest/{document_id}`

Delete a document and all its chunks/embeddings.

**Path Parameters**

| Parameter | Type | Description |
|---|---|---|
| `document_id` | `UUID` | Document UUID |

**Response 200**
```json
{
  "document_id": "550e8400-...",
  "status": "deleted",
  "message": "Document and all associated chunks deleted successfully"
}
```

---

### Chat

#### `POST /api/chat`

Send a question and receive an Agentic RAG response.

**Request Body**
```json
{
  "message": "What are the key safety requirements mentioned in chapter 3?",
  "session_id": "my-session-abc123",
  "stream": false,
  "history": [
    {"role": "user", "content": "Previous question"},
    {"role": "assistant", "content": "Previous answer"}
  ]
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `message` | `string` | required | User's question |
| `session_id` | `string` | auto-generated UUID | Session for memory continuity |
| `stream` | `boolean` | `false` | Enable SSE streaming |
| `history` | `array` | `[]` | Conversation history |

**Response 200 (non-streaming)**
```json
{
  "answer": "According to chapter 3 [Source 1], the key safety requirements are...\n\n## References\n1. safety_manual.pdf (p.23)",
  "session_id": "my-session-abc123",
  "sources": [
    {
      "document_id": "550e8400-...",
      "filename": "safety_manual.pdf",
      "page": 23,
      "section": "Chapter 3: Safety Requirements",
      "text_snippet": "The primary safety requirements include...",
      "relevance_score": 0.92
    }
  ],
  "agent_trace": {
    "routing": {"query_type": "factual", "refined_query": "..."},
    "retrieval": {"num_chunks": 10, "num_sources": 5},
    "synthesis": {"answer_length": 347}
  },
  "latency_ms": 4231.5
}
```

**Streaming Response** (when `stream: true`)
SSE stream of `StreamChunk` objects:
```
data: {"content": "According", "done": false}
data: {"content": " to", "done": false}
...
data: {"content": "", "done": true, "sources": [...]}
data: [DONE]
```

---

#### `DELETE /api/chat/{session_id}`

Clear conversation history for a session.

**Response 200**
```json
{"session_id": "my-session-abc123", "status": "cleared"}
```

---

### Evaluation

#### `POST /api/evaluate`

Evaluate a RAG response with RAGAs metrics.

**Request Body**
```json
{
  "question": "What are the main findings?",
  "answer": "The main findings include...",
  "contexts": [
    "Retrieved chunk 1 text...",
    "Retrieved chunk 2 text..."
  ],
  "ground_truth": "Optional reference answer for recall calculation"
}
```

**Response 200**
```json
{
  "question": "What are the main findings?",
  "faithfulness": 0.91,
  "answer_relevancy": 0.87,
  "context_precision": 0.80,
  "context_recall": 0.75,
  "overall_score": 0.849,
  "details": {
    "faithfulness": 0.91,
    "answer_relevancy": 0.87,
    "context_precision": 0.80,
    "context_recall": 0.75
  }
}
```

**Metric Weights**

| Metric | Weight |
|---|---|
| Faithfulness | 35% |
| Answer Relevancy | 30% |
| Context Precision | 20% |
| Context Recall | 15% |

---

#### `POST /api/evaluate/batch`

Evaluate multiple QA pairs.

**Request Body**
```json
{
  "samples": [
    {
      "question": "Q1",
      "answer": "A1",
      "contexts": ["ctx1"],
      "ground_truth": "GT1"
    }
  ]
}
```

**Response 200**
```json
{
  "results": [...],
  "aggregate": {
    "faithfulness": 0.88,
    "answer_relevancy": 0.84,
    "context_precision": 0.79,
    "context_recall": 0.71,
    "overall_score": 0.82
  }
}
```

---

#### `GET /api/evaluate/results`

Retrieve historical evaluation results.

**Query Parameters**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `limit` | `int` | `50` | Max results to return |
| `offset` | `int` | `0` | Pagination offset |

---

### OpenAI-Compatible Endpoints (for OpenWebUI)

#### `GET /v1/models`

Returns available models in OpenAI format.

**Response 200**
```json
{
  "object": "list",
  "data": [
    {
      "id": "agentic-rag",
      "object": "model",
      "owned_by": "agentic-rag-platform"
    }
  ]
}
```

---

#### `POST /v1/chat/completions`

OpenAI-compatible chat completions (used by OpenWebUI).

**Request Body** (OpenAI format)
```json
{
  "model": "agentic-rag",
  "messages": [
    {"role": "user", "content": "What does the document say about X?"}
  ],
  "stream": false
}
```

**Response 200**
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "model": "agentic-rag",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 87,
    "total_tokens": 99
  }
}
```

---

## Error Codes

| Code | Meaning |
|---|---|
| `400` | Bad request (invalid input) |
| `404` | Resource not found |
| `413` | Request entity too large |
| `500` | Internal server error (check logs) |
| `207` | Multi-status (partial success, e.g. health check) |
