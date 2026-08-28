"""
RAG Query Engine
Full pipeline: retrieve → rerank → synthesize with citations.
"""

from typing import Any

import structlog
from llama_index.llms.ollama import Ollama

from config import get_settings
from rag.retriever import HybridRetriever
from rag.reranker import LLMReranker
from observability.prompt_registry import PromptRegistry

logger = structlog.get_logger(__name__)
settings = get_settings()


class RAGQueryEngine:
    """
    Full RAG query engine.

    Pipeline:
    1. HybridRetriever → top-K candidates (vector + BM25)
    2. LLMReranker    → re-scores and selects top-N
    3. LLM synthesis  → generates grounded, cited answer
    """

    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = LLMReranker()
        self.llm = Ollama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            request_timeout=180.0,
            temperature=0.2,
        )
        self.prompt_registry = PromptRegistry()

    async def query(
        self,
        question: str,
        conversation_history: list[dict] = None,
    ) -> dict[str, Any]:
        """
        Execute the full RAG pipeline.

        Args:
            question: User's question
            conversation_history: Previous messages for context

        Returns:
            dict with answer, sources, and context used
        """
        logger.info("RAG query started", question=question[:100])

        # Step 1: Hybrid retrieval
        raw_chunks = await self.retriever.retrieve(question)

        if not raw_chunks:
            return {
                "answer": "I couldn't find relevant information in the knowledge base to answer your question. Please make sure documents have been ingested.",
                "sources": [],
                "contexts": [],
                "retrieved_chunks": 0,
            }

        # Step 2: Re-ranking
        reranked_chunks = await self.reranker.rerank(question, raw_chunks)

        # Step 3: Build context from top chunks
        contexts = []
        sources = []
        context_text = ""

        for i, chunk in enumerate(reranked_chunks):
            context_text += f"\n[Source {i+1}] {chunk['text']}\n"
            contexts.append(chunk["text"])

            meta = chunk.get("metadata", {})
            sources.append({
                "document_id": meta.get("doc_id", "unknown"),
                "filename": meta.get("filename", "unknown"),
                "page": meta.get("page", None),
                "section": meta.get("section", None),
                "text_snippet": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"],
                "relevance_score": chunk.get("rerank_score", chunk.get("score", 0.0)),
            })

        # Step 4: Get synthesis prompt from Phoenix PromptOps
        synthesis_prompt_template = await self.prompt_registry.get_prompt(
            "synthesis_prompt",
            fallback="""You are a helpful AI assistant answering questions based on document excerpts.

CONVERSATION HISTORY:
{history}

RELEVANT DOCUMENT EXCERPTS:
{context}

USER QUESTION: {question}

Instructions:
- Answer based ONLY on the provided document excerpts
- Be precise and cite sources using [Source N] notation
- If the answer is not in the excerpts, say so clearly
- Structure long answers with clear sections

ANSWER:""",
        )

        # Build history string
        history_text = ""
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 3 exchanges
                role = msg.get("role", "user")
                content = msg.get("content", "")
                history_text += f"{role.capitalize()}: {content}\n"

        synthesis_prompt = synthesis_prompt_template.format(
            history=history_text or "No previous conversation.",
            context=context_text,
            question=question,
        )

        # Step 5: LLM synthesis
        response = await self.llm.acomplete(synthesis_prompt)
        answer = response.text.strip()

        logger.info(
            "RAG query complete",
            retrieved=len(raw_chunks),
            reranked=len(reranked_chunks),
            answer_length=len(answer),
        )

        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts,
            "retrieved_chunks": len(raw_chunks),
            "reranked_chunks": len(reranked_chunks),
        }
