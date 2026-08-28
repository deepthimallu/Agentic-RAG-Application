"""
AgenticRAGCrew
Main CrewAI orchestrator: coordinates Router → Retriever → Synthesizer → Citation agents.
All LLM calls are traced via Arize Phoenix OpenInference instrumentation.
"""

import asyncio
import json
import re
from typing import Any

import structlog
from crewai import Crew, Task, Process
from crewai.llm import LLM

from config import get_settings
from agents.router_agent import create_router_agent
from agents.retriever_agent import create_retriever_agent
from agents.synthesizer_agent import create_synthesizer_agent
from agents.citation_agent import create_citation_agent
from rag.query_engine import RAGQueryEngine
from observability.prompt_registry import PromptRegistry

logger = structlog.get_logger(__name__)
settings = get_settings()


class AgenticRAGCrew:
    """
    Multi-agent RAG orchestrator using Crew.AI.

    Agents:
    1. RouterAgent     — Classifies query and reformulates if needed
    2. RetrieverAgent  — Executes hybrid retrieval + re-ranking
    3. SynthesizerAgent— Generates grounded answer with citations
    4. CitationAgent   — Validates and formats citations
    """

    def __init__(self):
        self.query_engine = RAGQueryEngine()
        self.prompt_registry = PromptRegistry()

        # Configure Crew LLM (Ollama)
        self.llm = LLM(
            model=f"ollama/{settings.ollama_llm_model}",
            base_url=settings.ollama_base_url,
            temperature=0.1,
        )

        # Create agents
        self.router = create_router_agent()
        self.retriever = create_retriever_agent()
        self.synthesizer = create_synthesizer_agent()
        self.citation = create_citation_agent()

        # Assign LLM to each agent
        for agent in [self.router, self.retriever, self.synthesizer, self.citation]:
            agent.llm = self.llm

    async def run(
        self,
        query: str,
        session_id: str,
        history: list = None,
    ) -> dict[str, Any]:
        """
        Execute the full multi-agent RAG pipeline.

        Args:
            query: User's question
            session_id: Conversation session ID
            history: Conversation history
        """
        logger.info("AgenticRAGCrew starting", session_id=session_id, query=query[:100])

        agent_trace = {}

        try:
            # ── Step 1: Route the query ──────────────────────────────────
            route_task = Task(
                description=f"""Analyse the following query and output a JSON object.

Query: "{query}"

Output JSON format:
{{
  "query_type": "factual|analytical|conversational|out_of_scope",
  "requires_context": true|false,
  "refined_query": "optionally improved query for retrieval",
  "reasoning": "brief explanation"
}}""",
                expected_output="A JSON object with query_type, requires_context, refined_query, reasoning",
                agent=self.router,
            )

            route_crew = Crew(
                agents=[self.router],
                tasks=[route_task],
                process=Process.sequential,
                verbose=False,
            )

            route_result = await asyncio.to_thread(route_crew.kickoff)
            route_output = str(route_result)

            # Parse routing decision
            routing = self._parse_json_safely(route_output)
            refined_query = routing.get("refined_query", query) or query
            query_type = routing.get("query_type", "factual")
            requires_context = routing.get("requires_context", True)

            agent_trace["routing"] = routing
            logger.info("Query routed", query_type=query_type, refined_query=refined_query[:80])

            # ── Step 2: RAG Retrieval + Re-ranking ──────────────────────
            if query_type == "out_of_scope":
                return {
                    "answer": f"I do not have sufficient information in the ingested document knowledge base to answer your question regarding '{query}'. Please upload the relevant document in the ingestion hub or ask a question related to your indexed knowledge base.",
                    "sources": [],
                    "agent_trace": agent_trace,
                    "query_type": query_type,
                }
            elif query_type == "conversational" and not requires_context:
                synth_task = Task(
                    description=f"""Respond informatively and professionally to the user's conversational message:
USER MESSAGE: "{query}"

If asked about identity or capabilities, state that you are the Document Intelligence Engine, an enterprise Contextual Agentic RAG platform powered by Docling, PGVector, LlamaIndex, and CrewAI.""",
                    expected_output="A helpful, professional conversational response",
                    agent=self.synthesizer,
                )
                synth_crew = Crew(agents=[self.synthesizer], tasks=[synth_task], process=Process.sequential, verbose=False)
                synth_result = await asyncio.to_thread(synth_crew.kickoff)
                return {
                    "answer": str(synth_result),
                    "sources": [],
                    "agent_trace": agent_trace,
                    "query_type": query_type,
                }

            # Standard Retrieval Workflow
            rag_result = await self.query_engine.query(
                question=refined_query,
                conversation_history=history,
            )
            raw_chunks = rag_result.get("contexts", [])
            sources = rag_result.get("sources", [])

            if not raw_chunks:
                return {
                    "answer": f"I do not have sufficient information in the ingested document knowledge base to answer your question regarding '{query}'. Please verify that the relevant document has been uploaded.",
                    "sources": [],
                    "agent_trace": agent_trace,
                    "query_type": query_type,
                }

            context_text = "\n\n".join(
                [f"[Source {i+1}] {ctx}" for i, ctx in enumerate(raw_chunks)]
            )

            agent_trace["retrieval"] = {
                "num_chunks": len(raw_chunks),
                "num_sources": len(sources),
            }

            # ── Step 3: Synthesis ────────────────────────────────────────
            history_text = self._format_history(history)

            synthesis_task = Task(
                description=f"""Generate a comprehensive answer to the user's question.

CONVERSATION HISTORY:
{history_text}

RETRIEVED CONTEXT:
{context_text[:8000]}  

USER QUESTION: {query}

Requirements:
- Answer ONLY based on the provided context
- Use [Source N] to cite specific passages
- If context doesn't contain the answer, clearly say so
- Structure the answer clearly""",
                expected_output="A comprehensive, well-cited answer to the user's question",
                agent=self.synthesizer,
            )

            synth_crew = Crew(
                agents=[self.synthesizer],
                tasks=[synthesis_task],
                process=Process.sequential,
                verbose=False,
            )

            synth_result = await asyncio.to_thread(synth_crew.kickoff)
            raw_answer = str(synth_result)

            agent_trace["synthesis"] = {"answer_length": len(raw_answer)}

            # ── Step 4: Citation Validation ──────────────────────────────
            sources_summary = "\n".join([
                f"[Source {i+1}] File: {s.get('filename','?')} | Page: {s.get('page','?')} | Section: {s.get('section','?')}"
                for i, s in enumerate(sources)
            ]) or "No sources available."

            citation_task = Task(
                description=f"""Validate and format citations in the following answer.

AVAILABLE SOURCES:
{sources_summary}

ANSWER TO VALIDATE:
{raw_answer}

Instructions:
1. Keep [Source N] references that match available sources
2. Remove any [Source N] references that don't match
3. Add a "References" section at the end listing all cited sources
4. Return the complete formatted answer""",
                expected_output="The final answer with validated citations and a References section",
                agent=self.citation,
            )

            citation_crew = Crew(
                agents=[self.citation],
                tasks=[citation_task],
                process=Process.sequential,
                verbose=False,
            )

            citation_result = await asyncio.to_thread(citation_crew.kickoff)
            final_answer = str(citation_result)

            agent_trace["citation"] = {"validated": True}

            logger.info(
                "AgenticRAGCrew complete",
                session_id=session_id,
                answer_length=len(final_answer),
                num_sources=len(sources),
            )

            return {
                "answer": final_answer,
                "sources": sources,
                "agent_trace": agent_trace,
                "query_type": query_type,
            }

        except Exception as e:
            logger.error("AgenticRAGCrew failed", error=str(e), exc_info=True)
            # Graceful degradation: fall back to direct RAG without agents
            logger.info("Falling back to direct RAG pipeline")
            try:
                rag_result = await self.query_engine.query(
                    question=query,
                    conversation_history=history,
                )
                return {
                    "answer": rag_result["answer"],
                    "sources": rag_result.get("sources", []),
                    "agent_trace": {"error": str(e), "fallback": "direct_rag"},
                }
            except Exception as e2:
                return {
                    "answer": f"I encountered an error processing your request: {str(e2)}",
                    "sources": [],
                    "agent_trace": {"error": str(e2)},
                }

    @staticmethod
    def _parse_json_safely(text: str) -> dict:
        """Extract and parse JSON from agent output, with fallback."""
        try:
            clean_text = text
            if "```json" in clean_text:
                clean_text = clean_text.split("```json", 1)[1].split("```", 1)[0]
            elif "```" in clean_text:
                clean_text = clean_text.split("```", 1)[1].split("```", 1)[0]

            start = clean_text.find("{")
            end = clean_text.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(clean_text[start:end])
        except Exception:
            pass
        return {"query_type": "factual", "requires_context": True, "refined_query": "", "reasoning": ""}

    @staticmethod
    def _format_history(history: list = None) -> str:
        """Format conversation history for prompt injection."""
        if not history:
            return "No previous conversation."
        formatted = []
        for msg in (history or [])[-6:]:
            if isinstance(msg, dict):
                role = str(msg.get("role", "user")).capitalize()
                content = str(msg.get("content", ""))
            elif hasattr(msg, "role") and hasattr(msg, "content"):
                role = str(msg.role).capitalize()
                content = str(msg.content)
            else:
                role = "User"
                content = str(msg)
            formatted.append(f"{role}: {content[:500]}")
        return "\n".join(formatted)
