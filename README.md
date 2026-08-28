# Agentic RAG Document Search Platform

> **Production-grade Agentic RAG system** powered by LlamaIndex, Crew.AI, Arize Phoenix, and OpenWebUI — fully containerised with Docker Compose.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-0.12-orange.svg)](https://www.llamaindex.ai/)
[![CrewAI](https://img.shields.io/badge/CrewAI-0.86-purple.svg)](https://crewai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Project Structure](#project-structure)
- [Development](#development)
- [Evaluation](#evaluation)
- [Observability](#observability)
- [References](#references)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Docker Compose                             │
│                                                                     │
│  ┌──────────────┐     ┌────────────────────────────────────────┐   │
│  │  OpenWebUI   │────▶│        FastAPI Backend (:8000)         │   │
│  │  (:3000)     │◀────│  /api/chat  /api/ingest  /api/eval     │   │
│  └──────────────┘     │  /v1/chat/completions (OpenAI compat)  │   │
│                        └───────────┬────────────────────────────┘   │
│                                    │                                │
│          ┌─────────────────────────┼──────────────────────┐        │
│          ▼                         ▼                        ▼        │
│   ┌─────────────┐    ┌─────────────────────┐  ┌──────────────────┐ │
│   │  Crew.AI    │    │  LlamaIndex RAG      │  │  Arize Phoenix   │ │
│   │ 4 Agents:   │    │  Hybrid Retrieval    │  │  (:6006)         │ │
│   │ Router      │    │  Vector + BM25 + RRF │  │  Tracing + Prompts│ │
│   │ Retriever   │    │  LLM Re-ranking      │  └──────────────────┘ │
│   │ Synthesizer │    └──────────┬──────────┘                       │
│   │ Citation    │               │                                   │
│   └─────────────┘        ┌──────┴──────┐                           │
│                           │  PGVector   │    ┌──────────────┐       │
│   ┌─────────────┐        │ PostgreSQL  │    │    Ollama    │       │
│   │   Docling   │        │ (:5432)     │    │  (:11434)    │       │
│   │  PDF Parser │        └─────────────┘    │ llama3.2:3b  │       │
│   └─────────────┘                           │ nomic-embed  │       │
│                                             └──────────────┘       │
│   ┌─────────────┐    ┌─────────────────────┐                       │
│   │   RAGAs     │    │      Redis           │                       │
│   │ Evaluator   │    │  Conversation Memory │                       │
│   └─────────────┘    └─────────────────────┘                       │
└─────────────────────────────────────────────────────────────────────┘
```

### Multi-Agent Pipeline

```
User Query
    │
    ▼
[1] RouterAgent ──── Classifies query, reformulates for retrieval
    │
    ▼
[2] RetrieverAgent ── Hybrid Vector+BM25 retrieval → LLM Re-ranking
    │
    ▼
[3] SynthesizerAgent ─ Generates grounded answer with [Source N] citations
    │
    ▼
[4] CitationAgent ─── Validates citations, adds References section
    │
    ▼
Final Answer → OpenWebUI
```

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| **Document Parsing** | [Docling](https://github.com/DS4SD/docling) | PDF → structured text, tables, OCR |
| **Vector Store** | [PGVector](https://github.com/pgvector/pgvector) + PostgreSQL | Embedding storage + HNSW index |
| **RAG Framework** | [LlamaIndex](https://www.llamaindex.ai/) | Query engine, hybrid retrieval |
| **Multi-Agent** | [Crew.AI](https://crewai.com/) | Agent orchestration (Router/Retriever/Synthesizer/Citation) |
| **LLM Provider** | [Ollama](https://ollama.ai/) (`llama3.2:3b`) | Local LLM inference |
| **Embeddings** | [Ollama](https://ollama.ai/) (`nomic-embed-text`) | Local embedding generation |
| **Tracing** | [Arize Phoenix](https://phoenix.arize.com/) | PromptOps + inference tracing |
| **Evaluation** | [RAGAs](https://docs.ragas.io/) | Pipeline quality metrics |
| **Frontend** | [OpenWebUI](https://github.com/open-webui/open-webui) | Chat interface |
| **Memory** | Redis | Conversation history (sliding window) |
| **Backend** | FastAPI | REST API + OpenAI-compatible endpoint |

---

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (v24+)
- [Docker Compose](https://docs.docker.com/compose/) v2.20+
- At least **16 GB RAM** (Ollama + models require ~8 GB)
- At least **20 GB disk** (Ollama models + data)

> **No external API keys required** — everything runs locally via Ollama.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/deepthimallu/Agentic-RAG-Application.git
cd Agentic-RAG-Application
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if you need to change ports or passwords
```

### 3. Start all services

```bash
docker compose up --build -d
```

This will:
- Start PostgreSQL with pgvector enabled
- Start Redis for conversation memory
- Start Ollama and **automatically pull** `llama3.2:3b` and `nomic-embed-text`
- Start Arize Phoenix for tracing
- Build and start the FastAPI backend
- Start OpenWebUI

> **Note:** First startup takes 5-10 minutes as Ollama downloads ~2 GB of models.

### 4. Verify all services are healthy

```bash
curl http://localhost:8000/api/health
```

Expected response:
```json
{
  "status": "healthy",
  "services": {
    "postgres": {"status": "healthy"},
    "redis": {"status": "healthy"},
    "ollama": {"status": "healthy", "models": ["llama3.2:3b", "nomic-embed-text"]},
    "phoenix": {"status": "healthy"}
  }
}
```

### 5. Ingest documents

```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "file=@/path/to/your/document.pdf"
```

### 6. Open the chat interface

Navigate to **http://localhost:3000** and start chatting!

---

## Service URLs

| Service | URL | Purpose |
|---|---|---|
| OpenWebUI | http://localhost:3000 | Chat interface |
| Backend API | http://localhost:8000 | REST API |
| Swagger UI | http://localhost:8000/docs | API documentation |
| ReDoc | http://localhost:8000/redoc | Alternative API docs |
| Arize Phoenix | http://localhost:6006 | Tracing + PromptOps |
| Ollama | http://localhost:11434 | LLM model server |
| PostgreSQL | localhost:5432 | Vector database |
| Redis | localhost:6379 | Conversation memory |

---

## Configuration

All configuration is via environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_LLM_MODEL` | `llama3.2:3b` | LLM model for generation |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `10` | Candidates from vector store |
| `TOP_K_RERANK` | `5` | Final chunks after re-ranking |
| `EMBED_DIM` | `768` | Embedding dimension (nomic-embed-text) |

### Changing the LLM Model

```bash
# Edit .env
OLLAMA_LLM_MODEL=llama3.1:8b

# Restart to pull the new model
docker compose restart ollama-init backend
```

---

## API Reference

Full Swagger documentation is available at **http://localhost:8000/docs**.

### POST `/api/ingest`
Upload a PDF document to the knowledge base.

```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "file=@document.pdf"
```

### GET `/api/ingest/docs`
List all ingested documents.

```bash
curl http://localhost:8000/api/ingest/docs
```

### POST `/api/chat`
Send a question and receive a cited RAG answer.

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are the key findings?",
    "session_id": "my-session-123",
    "stream": false
  }'
```

### POST `/api/evaluate`
Evaluate a RAG response with RAGAs metrics.

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic?",
    "answer": "The document covers...",
    "contexts": ["Context chunk 1...", "Context chunk 2..."],
    "ground_truth": "Optional reference answer"
  }'
```

### POST `/v1/chat/completions`
OpenAI-compatible endpoint (used by OpenWebUI).

---

## Project Structure

```
agentic-rag/
├── docker-compose.yml          # Full stack orchestration
├── .env.example                # Environment variable template
├── README.md                   # This file
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Settings management
│   │
│   ├── api/
│   │   ├── models/             # Pydantic request/response models
│   │   └── routes/             # API route handlers
│   │
│   ├── ingestion/              # Document ingestion pipeline
│   │   ├── docling_parser.py   # Docling PDF extraction
│   │   ├── chunker.py          # Semantic chunking
│   │   └── pipeline.py         # Ingestion orchestrator
│   │
│   ├── rag/                    # RAG pipeline
│   │   ├── index.py            # LlamaIndex + PGVector setup
│   │   ├── retriever.py        # Hybrid retriever (vector + BM25 + RRF)
│   │   ├── reranker.py         # LLM-based re-ranker
│   │   └── query_engine.py     # Full RAG query engine
│   │
│   ├── agents/                 # CrewAI multi-agent system
│   │   ├── crew.py             # Main orchestrator
│   │   ├── router_agent.py     # Query classification
│   │   ├── retriever_agent.py  # Retrieval execution
│   │   ├── synthesizer_agent.py# Answer generation
│   │   └── citation_agent.py   # Citation validation
│   │
│   ├── memory/
│   │   └── conversation.py     # Redis conversation memory
│   │
│   ├── observability/
│   │   ├── phoenix_client.py   # Arize Phoenix setup
│   │   └── prompt_registry.py  # PromptOps: load/store prompts
│   │
│   ├── evaluation/
│   │   └── ragas_evaluator.py  # RAGAs evaluation pipeline
│   │
│   └── tests/                  # Test suite
│
├── scripts/
│   └── init_db.sql             # PostgreSQL schema
│
├── data/                       # Upload your PDFs here
│   └── uploads/
│
└── docs/
    ├── architecture.md
    ├── api_reference.md
    └── interview_presentation_guide.md
```

---

## Development

### Running tests

```bash
# Inside the backend container
docker compose exec backend pytest tests/ -v

# Or locally (with venv)
cd backend
pip install -r requirements.txt
pytest tests/ -v
```

### Hot reload

The backend container mounts `./backend:/app` and runs with `--reload`, so code changes take effect immediately without restarting.

### Viewing logs

```bash
docker compose logs -f backend
docker compose logs -f ollama
```

---

## Evaluation

The `/api/evaluate` endpoint runs **RAGAs** metrics on any QA pair:

| Metric | Weight | Description |
|---|---|---|
| Faithfulness | 35% | Answer grounded in context |
| Answer Relevancy | 30% | Answer addresses the question |
| Context Precision | 20% | Retrieved chunks are relevant |
| Context Recall | 15% | Contexts cover ground truth |

Run batch evaluation:
```bash
curl -X POST http://localhost:8000/api/evaluate/batch \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {
        "question": "...",
        "answer": "...",
        "contexts": ["..."],
        "ground_truth": "..."
      }
    ]
  }'
```

View historical results: `GET /api/evaluate/results`

---

## Observability

### Arize Phoenix (http://localhost:6006)

Phoenix provides:
- **Traces**: Every LLM call, retrieval, and agent step is traced
- **PromptOps**: View and edit prompts live in the UI
- **Span analytics**: Latency, token usage, error rates

Prompts are automatically registered on startup and can be **edited live in Phoenix UI** — changes take effect on next query without redeployment.

### Structured Logging

All logs are JSON-formatted in production:
```bash
docker compose logs -f backend | jq .
```

---

## References

- [Docling Documentation](https://ds4sd.github.io/docling/)
- [LlamaIndex PGVector Store](https://docs.llamaindex.ai/en/stable/examples/vector_stores/postgres/)
- [Crew.AI Documentation](https://docs.crewai.com/)
- [Arize Phoenix](https://docs.arize.com/phoenix)
- [RAGAs Documentation](https://docs.ragas.io/)
- [OpenWebUI](https://github.com/open-webui/open-webui)
- [pgvector](https://github.com/pgvector/pgvector)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
