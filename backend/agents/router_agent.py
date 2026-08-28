"""
Router Agent
Classifies the query to select the best retrieval strategy.
"""

from crewai import Agent
from llama_index.llms.ollama import Ollama

from config import get_settings

settings = get_settings()


def create_router_agent() -> Agent:
    """
    RouterAgent: Analyses the incoming query and decides retrieval strategy.

    Output: JSON with:
    - query_type: factual | analytical | conversational | out_of_scope
    - requires_context: bool
    - refined_query: string (optionally reformulated for better retrieval)
    - reasoning: string
    """
    return Agent(
        role="Query Router",
        goal=(
            "Analyse the user's question and classify it to select the optimal retrieval strategy. "
            "Output a JSON object with query_type, requires_context, refined_query, and reasoning."
        ),
        backstory=(
            "You are an expert NLP engineer specialising in query understanding. "
            "You analyse questions to understand their intent, complexity, and the best "
            "strategy to retrieve accurate answers from a document knowledge base."
        ),
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )
