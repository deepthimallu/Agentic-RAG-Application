"""
Evaluation API routes.
POST /api/evaluate       — Evaluate a QA pair with RAGAs metrics
POST /api/evaluate/batch — Batch evaluate multiple QA pairs
GET  /api/evaluate/results — Get historical evaluation results
"""

from typing import Any
import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import get_settings
from evaluation.ragas_evaluator import RAGAsEvaluator

router = APIRouter()
logger = structlog.get_logger(__name__)
settings = get_settings()


class EvaluationRequest(BaseModel):
    question: str = Field(..., description="The user's question")
    answer: str = Field(..., description="The generated answer to evaluate")
    contexts: list[str] = Field(..., description="Retrieved context chunks used to generate the answer")
    ground_truth: str = Field(default="", description="Reference answer (optional, improves recall score)")
    session_id: str = Field(default="", description="Session ID for traceability")


class EvaluationResult(BaseModel):
    question: str
    faithfulness: float = Field(..., description="How factually grounded the answer is in the contexts (0-1)")
    answer_relevancy: float = Field(..., description="How relevant the answer is to the question (0-1)")
    context_precision: float = Field(..., description="What fraction of contexts are relevant (0-1)")
    context_recall: float = Field(default=0.0, description="How much of the ground truth is covered (0-1)")
    overall_score: float = Field(..., description="Weighted average of all metrics (0-1)")
    details: dict[str, Any] = Field(default={})


class BatchEvaluationRequest(BaseModel):
    samples: list[EvaluationRequest]


class BatchEvaluationResult(BaseModel):
    results: list[EvaluationResult]
    aggregate: dict[str, float]


@router.post(
    "/evaluate",
    response_model=EvaluationResult,
    summary="Evaluate a RAG response with RAGAs metrics",
)
async def evaluate_response(request: EvaluationRequest):
    """
    Evaluate the quality of a RAG-generated answer using **RAGAs** metrics:

    | Metric | Description |
    |---|---|
    | `faithfulness` | Answer is grounded in provided contexts |
    | `answer_relevancy` | Answer directly addresses the question |
    | `context_precision` | Retrieved contexts are relevant |
    | `context_recall` | Contexts cover the ground truth (needs ground_truth) |
    | `overall_score` | Weighted mean of all metrics |
    """
    try:
        evaluator = RAGAsEvaluator()
        result = await evaluator.evaluate_single(
            question=request.question,
            answer=request.answer,
            contexts=request.contexts,
            ground_truth=request.ground_truth if request.ground_truth else None,
        )
        return EvaluationResult(**result)
    except Exception as e:
        logger.error("Evaluation failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@router.post(
    "/evaluate/batch",
    response_model=BatchEvaluationResult,
    summary="Batch evaluate multiple QA pairs",
)
async def batch_evaluate(request: BatchEvaluationRequest):
    """Evaluate multiple QA pairs and return aggregate statistics."""
    if not request.samples:
        raise HTTPException(status_code=400, detail="At least one sample required")

    try:
        evaluator = RAGAsEvaluator()
        results = await evaluator.evaluate_batch(
            samples=[
                {
                    "question": s.question,
                    "answer": s.answer,
                    "contexts": s.contexts,
                    "ground_truth": s.ground_truth,
                }
                for s in request.samples
            ]
        )
        return results
    except Exception as e:
        logger.error("Batch evaluation failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/evaluate/results",
    summary="Get historical evaluation results",
)
async def get_evaluation_results(limit: int = 50, offset: int = 0):
    """Retrieve historical evaluation results from the database."""
    try:
        import asyncpg
        conn = await asyncpg.connect(
            settings.async_postgres_url.replace("+asyncpg", "")
        )
        rows = await conn.fetch(
            """
            SELECT * FROM evaluation_results
            ORDER BY created_at DESC
            LIMIT $1 OFFSET $2
            """,
            limit,
            offset,
        )
        await conn.close()
        return {"results": [dict(r) for r in rows], "total": len(rows)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
