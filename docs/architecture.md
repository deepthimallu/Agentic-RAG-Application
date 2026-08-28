# System Architecture

## Overview

The Agentic RAG platform implements a **Contextual Agentic Retrieval-Augmented Generation** system. This document provides technical depth on each architectural component.

---

## Design Principles

1. **Agentic over monolithic** — Multi-agent decomposition allows each agent to specialise, improving accuracy over a single LLM call
2. **Hybrid retrieval** — Vector + keyword search captures both semantic and exact-match relevance
3. **Re-ranking** — LLM-based cross-encoder re-ranking significantly improves precision over cosine similarity alone
4. **Observability-first** — All inference calls are traced before any business logic is written
5. **Graceful degradation** — If agents fail, the system falls back to direct RAG; if RAG fails, it returns a clear error message
6. **Prompt externalisation** — All prompts are stored in Arize Phoenix PromptOps, editable without code changes

---

## Document Ingestion Pipeline

```
PDF File
   │
   ▼
[Docling DocumentConverter]
   │  - OCR (Tesseract backend)
   │  - Table structure extraction (TableFormer ACCURATE mode)
   │  - Reading order preservation
   │  - Image detection
   │
   ▼
Structured Elements []
   │  Each element: {type, text, page, section, is_table, is_heading}
   │
   ▼
[SemanticChunker]
   │  - Tables → always single chunks (never split)
   │  - Headings → update section context
   │  - Text → accumulate to chunk_size (512 tokens)
   │  - Split at sentence boundaries
   │  - Overlap (64 tokens) for context continuity
   │
   ▼
Chunks [] with rich metadata
   │  {text, doc_id, chunk_id, filename, page, section, is_table, token_count}
   │
   ▼
[OllamaEmbedding: nomic-embed-text]
   │  768-dimensional dense vectors
   │
   ▼
[PGVectorStore]
   - HNSW index (m=16, ef_construction=64)
   - Vector cosine similarity search
   - Full-text (BM25) GIN index
```

### Chunking Strategy

| Scenario | Strategy |
|---|---|
| Normal paragraphs | Accumulate to 512 tokens, split at sentence boundary |
| Tables | Always a single chunk, never split |
| Long elements (>512 tokens) | Split at sentence boundaries with overlap |
| Overlap | Last 64 tokens of previous chunk prepended |
| Metadata | Page, section, filename, chunk_index always attached |

---

## Retrieval Architecture

### Hybrid Retrieval (QueryFusionRetriever)

```
Query: "What are the safety requirements?"
    │
    ├──▶ [Vector Retriever (HNSW)]
    │    Semantic similarity → Top-10 candidates
    │
    ├──▶ [BM25 Retriever]  
    │    Keyword match → Top-10 candidates
    │
    └──▶ [Reciprocal Rank Fusion (RRF)]
         Score = Σ 1/(60 + rank_i)
         Merged, deduplicated Top-10
```

**Why RRF?** RRF is parameter-free, robust, and empirically outperforms linear combination weighting for most retrieval tasks.

### LLM Re-ranking

After fusion, the top-10 candidates are individually scored by the LLM:

```
For each chunk:
  prompt = "Rate relevance of passage to query: 0-10"
  score = LLM(query + chunk[:1000])
  
Sort by score → Take top-5
```

This cross-encoder approach achieves higher precision than pure cosine similarity at the cost of additional LLM calls.

---

## Multi-Agent Architecture (Crew.AI)

### Agent Responsibilities

| Agent | Input | Output | LLM Calls |
|---|---|---|---|
| RouterAgent | Raw query | JSON: {query_type, refined_query} | 1 |
| RetrieverAgent | Refined query | (delegates to RAG engine) | 0 + N (reranker) |
| SynthesizerAgent | Query + context + history | Raw answer with [Source N] | 1 |
| CitationAgent | Raw answer + sources | Validated answer + References | 1 |

**Total LLM calls per query: ~3-4 for agents + N for reranking (N = number of candidates)**

### Graceful Degradation

```
AgenticRAGCrew.run()
    │
    ├─ try: Full 4-agent pipeline
    │         │
    │         └─ except: Log error
    │
    └─ fallback: RAGQueryEngine.query() (direct RAG, no agents)
                  │
                  └─ except: Return error message to user
```

---

## Conversation Memory

```
Redis Key: conv:{session_id}
Type: List (RPUSH / LRANGE)
Max length: 10 messages (LTRIM)
TTL: 24 hours (EXPIRE)

Message format:
{
  "role": "user|assistant|system",
  "content": "...",
  "sources": [...],
  "timestamp": "ISO8601"
}
```

Memory is injected into the SynthesizerAgent's prompt as conversation history, enabling coherent multi-turn conversations.

---

## Observability Stack

### Arize Phoenix Integration

```
FastAPI startup
    │
    └─▶ setup_phoenix_tracing()
         │
         ├─ OTLPSpanExporter → Phoenix gRPC (:4317)
         ├─ LlamaIndexInstrumentor().instrument()  # Auto-traces all LlamaIndex calls
         └─ CrewAIInstrumentor().instrument()       # Auto-traces all CrewAI agent tasks

Each LLM call generates a span:
- Input tokens
- Output tokens  
- Latency
- Model name
- Prompt template used
```

### Prompt Registry Flow

```
Backend startup → PromptRegistry.initialize_prompts()
    │
    └─▶ POST /v1/prompts to Phoenix (for each default prompt)
         Phoenix stores: name, template, version, created_at

At inference time → PromptRegistry.get_prompt("synthesis_prompt")
    │
    ├─ 1. Check in-memory cache
    ├─ 2. GET /v1/prompts?name=synthesis_prompt from Phoenix
    └─ 3. Fallback to hardcoded default
```

**Edit prompts without code changes** — modify prompts in Phoenix UI, they take effect on next cache miss.

---

## Database Schema

```sql
documents           -- Document metadata + ingestion status
document_chunks     -- Text chunks + 768-dim vectors
llama_index_embeddings -- LlamaIndex native PGVector table
conversation_sessions  -- Session tracking
conversation_messages  -- Full message history
evaluation_results  -- RAGAs metric scores
```

### PGVector Index

```sql
CREATE INDEX chunks_embedding_hnsw_idx
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

HNSW parameters:
- `m=16`: 16 connections per node (good balance of speed/recall)
- `ef_construction=64`: Build-time search width
- `ef_search=40`: Query-time search width (set per query)

---

## OpenWebUI Integration

OpenWebUI is configured to use our backend as an **OpenAI-compatible API provider**:

```
OPENAI_API_BASE_URL=http://backend:8000/v1
OPENAI_API_KEY=not-needed
```

OpenWebUI calls `GET /v1/models` to discover models, then `POST /v1/chat/completions` for queries. Our backend maps these to the Agentic RAG pipeline and returns responses in standard OpenAI format.

**Streaming**: Supported via SSE, matching OpenWebUI's streaming expectations.
