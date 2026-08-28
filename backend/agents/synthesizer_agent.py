"""
Synthesizer Agent
Generates a grounded, well-structured answer from retrieved context.
"""

from crewai import Agent

from config import get_settings

settings = get_settings()


def create_synthesizer_agent() -> Agent:
    """
    SynthesizerAgent: Generates a comprehensive answer grounded in retrieved context.

    Ensures:
    - Every claim is supported by the provided context
    - Citations reference specific sources
    - The answer directly addresses the user's question
    """
    return Agent(
        role="Answer Synthesizer",
        goal=(
            "Generate a comprehensive, accurate, and well-structured answer to the user's "
            "question based exclusively on the provided document context. "
            "Use [Source N] notation to cite specific passages."
        ),
        backstory=(
            "You are a senior knowledge analyst who excels at synthesising complex "
            "information from multiple sources into clear, accurate, and well-cited answers. "
            "You never hallucinate — if the context doesn't contain the answer, you say so."
        ),
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )
