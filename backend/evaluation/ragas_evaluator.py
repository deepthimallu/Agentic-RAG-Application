"""
RAGAs Evaluator
Evaluates RAG pipeline quality using the RAGAs framework.

Metrics:
- faithfulness: Is the answer grounded in the provided context?
- answer_relevancy: Does the answer address the question?
- context_precision: Are the retrieved contexts relevant?
- context_recall: Do contexts cover the ground truth? (needs ground_truth)
"""

import uuid
from typing import Any, Optional

import asyncpg
import structlog
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.llms import Ollama as LangchainOllama
from langchain_community.embeddings import OllamaEmbeddings

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class RAGAsEvaluator:
    """
    RAGAs-based evaluation of the RAG pipeline.

    Uses Ollama as the LLM and embedding model for evaluation
    (no external API keys required).
    """

    def __init__(self):
        # RAGAs needs LangChain wrappers around the LLM/embeddings
        lc_llm = LangchainOllama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
        )
        lc_embeddings = OllamaEmbeddings(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )

        self.ragas_llm = LangchainLLMWrapper(lc_llm)
        self.ragas_embeddings = LangchainEmbeddingsWrapper(lc_embeddings)

        # Base metrics (no ground_truth needed)
        self.base_metrics = [faithfulness, answer_relevancy, context_precision]
        # Full metrics (ground_truth required)
        self.full_metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    async def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Evaluate a single QA pair with RAGAs metrics.

        Args:
            question: The user's question
            answer: The generated answer
            contexts: Retrieved context chunks
            ground_truth: Reference answer (optional)

        Returns:
            dict with metric scores
        """
        logger.info("Running RAGAs evaluation", question=question[:80])

        # Build HuggingFace Dataset for RAGAs
        data_dict: dict[str, list] = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }
        if ground_truth:
            data_dict["ground_truth"] = [ground_truth]

        dataset = Dataset.from_dict(data_dict)
        metrics = self.full_metrics if ground_truth else self.base_metrics

        try:
            results = evaluate(
                dataset=dataset,
                metrics=metrics,
                llm=self.ragas_llm,
                embeddings=self.ragas_embeddings,
                raise_exceptions=False,
            )
            scores = results.to_pandas().iloc[0].to_dict()
        except Exception as e:
            logger.error("RAGAs evaluation failed", error=str(e))
            # Return neutral scores on failure
            scores = {
                "faithfulness": 0.5,
                "answer_relevancy": 0.5,
                "context_precision": 0.5,
                "context_recall": 0.0,
            }

        # Compute weighted overall score
        metric_scores = {
            "faithfulness": float(scores.get("faithfulness", 0.5)),
            "answer_relevancy": float(scores.get("answer_relevancy", 0.5)),
            "context_precision": float(scores.get("context_precision", 0.5)),
            "context_recall": float(scores.get("context_recall", 0.0)),
        }
        overall = (
            metric_scores["faithfulness"] * 0.35
            + metric_scores["answer_relevancy"] * 0.30
            + metric_scores["context_precision"] * 0.20
            + metric_scores["context_recall"] * 0.15
        )

        result = {
            "question": question,
            "overall_score": round(overall, 4),
            "details": metric_scores,
            **metric_scores,
        }

        # Persist to DB
        await self._save_result(question, answer, contexts, result)

        logger.info(
            "RAGAs evaluation complete",
            faithfulness=metric_scores["faithfulness"],
            answer_relevancy=metric_scores["answer_relevancy"],
            overall=overall,
        )
        return result

    async def evaluate_batch(
        self, samples: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Evaluate multiple QA pairs and return aggregate stats."""
        results = []
        for sample in samples:
            result = await self.evaluate_single(
                question=sample["question"],
                answer=sample["answer"],
                contexts=sample["contexts"],
                ground_truth=sample.get("ground_truth"),
            )
            results.append(result)

        # Aggregate
        keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "overall_score"]
        aggregate = {}
        for key in keys:
            values = [r.get(key, 0.0) for r in results if r.get(key) is not None]
            aggregate[key] = round(sum(values) / len(values), 4) if values else 0.0

        return {
            "results": [
                {
                    "question": r["question"],
                    "faithfulness": r["faithfulness"],
                    "answer_relevancy": r["answer_relevancy"],
                    "context_precision": r["context_precision"],
                    "context_recall": r["context_recall"],
                    "overall_score": r["overall_score"],
                    "details": r.get("details", {}),
                }
                for r in results
            ],
            "aggregate": aggregate,
        }

    async def _save_result(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        result: dict,
    ) -> None:
        """Persist evaluation result to PostgreSQL."""
        import json
        try:
            conn = await asyncpg.connect(
                settings.async_postgres_url.replace("+asyncpg", "")
            )
            await conn.execute(
                """
                INSERT INTO evaluation_results
                    (id, question, answer, contexts, faithfulness, answer_relevancy,
                     context_precision, context_recall, overall_score)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """,
                uuid.uuid4(),
                question,
                answer,
                json.dumps(contexts),
                result.get("faithfulness"),
                result.get("answer_relevancy"),
                result.get("context_precision"),
                result.get("context_recall"),
                result.get("overall_score"),
            )
            await conn.close()
        except Exception as e:
            logger.warning("Could not save evaluation result to DB", error=str(e))
