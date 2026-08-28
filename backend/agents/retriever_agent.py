"""
Retriever Agent
Executes hybrid retrieval and returns relevant chunks.
"""

from crewai import Agent

from config import get_settings

settings = get_settings()


def create_retriever_agent() -> Agent:
    """
    RetrieverAgent: Executes the retrieval strategy chosen by the RouterAgent.

    Uses hybrid vector + BM25 retrieval followed by LLM re-ranking.
    """
    return Agent(
        role="Document Retriever",
        goal=(
            "Retrieve the most relevant document chunks from the knowledge base "
            "for the given query. Use hybrid retrieval (semantic + keyword) and "
            "apply re-ranking to maximise relevance."
        ),
        backstory=(
            "You are a senior information retrieval specialist with expertise in "
            "vector databases and lexical search. You know how to combine different "
            "retrieval signals to maximise both recall and precision."
        ),
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )
