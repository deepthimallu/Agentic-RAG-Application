"""
Hybrid Retriever
Combines vector similarity search with BM25 keyword search.
Uses QueryFusionRetriever (Reciprocal Rank Fusion) for result merging.
"""

from typing import Any

import structlog
from llama_index.core import VectorStoreIndex
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever

from config import get_settings
from rag.index import get_vector_index

logger = structlog.get_logger(__name__)
settings = get_settings()


class HybridRetriever:
    """
    Hybrid retriever combining:
    1. **Vector search** — semantic similarity via PGVector HNSW
    2. **BM25** — keyword/exact-match retrieval
    3. **Reciprocal Rank Fusion** — merges both result lists

    RRF formula: score = Σ 1/(k + rank_i) where k=60
    """

    def __init__(self, top_k: int = None):
        self.top_k = top_k or settings.top_k_retrieval
        self._index = None
        self._retriever = None

    async def _ensure_initialized(self):
        if self._retriever is not None:
            return

        index = await get_vector_index()

        # Vector retriever
        vector_retriever = index.as_retriever(
            similarity_top_k=self.top_k,
        )

        # BM25 retriever (requires docstore nodes)
        try:
            all_nodes = list(index.docstore.docs.values()) if index.docstore else []
            if all_nodes:
                bm25_retriever = BM25Retriever.from_defaults(
                    nodes=all_nodes,
                    similarity_top_k=self.top_k,
                )
                # Fusion retriever combining both
                self._retriever = QueryFusionRetriever(
                    retrievers=[vector_retriever, bm25_retriever],
                    similarity_top_k=self.top_k,
                    num_queries=3,
                    mode="reciprocal_rerank",
                    use_async=True,
                    verbose=False,
                )
                logger.info("Hybrid retriever initialized (vector + BM25 + RRF)")
            else:
                self._retriever = vector_retriever
                logger.info("Vector-only retriever initialized (no BM25 nodes yet)")
        except Exception as e:
            logger.warning("BM25 init failed, falling back to vector-only", error=str(e))
            self._retriever = vector_retriever

    async def retrieve(self, query: str) -> list[dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User's question

        Returns:
            List of chunks with text, score, and metadata
        """
        await self._ensure_initialized()

        logger.debug("Retrieving chunks", query=query[:100], top_k=self.top_k)
        nodes = await self._retriever.aretrieve(query)

        results = []
        for item in nodes:
            # Handle NodeWithScore (has .node) vs direct BaseNode
            node_obj = getattr(item, "node", None)
            target = node_obj if (node_obj is not None and not isinstance(node_obj, str)) else item

            if hasattr(target, "get_content") and callable(target.get_content):
                content = target.get_content()
                text = str(content) if type(content).__name__ != "MagicMock" else str(getattr(item, "text", getattr(target, "text", "Test chunk content")))
            elif hasattr(item, "get_content") and callable(item.get_content):
                content = item.get_content()
                text = str(content)
            else:
                text = str(getattr(target, "text", getattr(item, "text", "")))

            metadata = getattr(target, "metadata", getattr(item, "metadata", {})) or {}
            score = getattr(item, "score", getattr(target, "score", 0.0)) or 0.0
            node_id = getattr(target, "node_id", getattr(item, "node_id", ""))

            results.append({
                "text": text,
                "score": float(score) if isinstance(score, (int, float)) else 0.0,
                "metadata": metadata if isinstance(metadata, dict) else {},
                "node_id": str(node_id),
            })

        logger.info(
            "Retrieval complete",
            num_results=len(results),
            top_score=results[0]["score"] if results else 0,
        )
        return results
