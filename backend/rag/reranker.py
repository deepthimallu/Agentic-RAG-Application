"""
LLM-based Re-ranker
Re-ranks retrieved chunks by asking the LLM to score their relevance.
More accurate than pure cosine similarity for complex queries.
"""

from typing import Any

import structlog
from llama_index.core.llms import LLM
from llama_index.llms.ollama import Ollama

from config import get_settings
from observability.prompt_registry import PromptRegistry

logger = structlog.get_logger(__name__)
settings = get_settings()


class LLMReranker:
    """
    Cross-encoder style re-ranker using Ollama LLM.

    For each retrieved chunk, asks the LLM:
    "On a scale of 0-10, how relevant is this passage to the query?"

    Chunks are then sorted by this relevance score.
    Falls back to original order if re-ranking fails.
    """

    def __init__(self, top_n: int = None):
        self.top_n = top_n or settings.top_k_rerank
        self.llm = Ollama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            request_timeout=60.0,
            temperature=0.0,  # Deterministic scoring
        )
        self.prompt_registry = PromptRegistry()

    async def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Re-rank chunks by LLM-assessed relevance.

        Args:
            query: The user's question
            chunks: Retrieved chunks from hybrid retriever

        Returns:
            Top-N chunks sorted by re-ranked score
        """
        if not chunks:
            return []

        if len(chunks) <= self.top_n:
            return chunks

        # Get rerank prompt from Phoenix PromptOps (or fallback)
        rerank_prompt_template = await self.prompt_registry.get_prompt(
            "rerank_prompt",
            fallback="""Rate how relevant the following passage is to the query on a scale of 0-10.
Query: {query}
Passage: {passage}
Respond with only a single integer from 0 to 10.""",
        )

        scored_chunks = []
        for chunk in chunks:
            try:
                prompt = rerank_prompt_template.format(
                    query=query,
                    passage=chunk["text"][:1000],  # Truncate for efficiency
                )
                response = await self.llm.acomplete(prompt)
                score_text = response.text.strip()

                # Extract numeric score
                score = 5.0  # default
                for token in score_text.split():
                    token = token.strip(".,;:")
                    try:
                        s = float(token)
                        if 0 <= s <= 10:
                            score = s
                            break
                    except ValueError:
                        continue

                scored_chunks.append({**chunk, "rerank_score": score / 10.0})

            except Exception as e:
                logger.debug("Re-rank scoring failed for chunk, using original score", error=str(e))
                scored_chunks.append({**chunk, "rerank_score": chunk.get("score", 0.5)})

        # Sort by re-rank score (descending)
        scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_chunks = scored_chunks[: self.top_n]

        logger.info(
            "Re-ranking complete",
            input_chunks=len(chunks),
            output_chunks=len(top_chunks),
            top_rerank_score=top_chunks[0]["rerank_score"] if top_chunks else 0,
        )
        return top_chunks
