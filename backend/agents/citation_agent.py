"""
Citation Agent
Validates citations and formats source references in the final answer.
"""

from crewai import Agent

from config import get_settings

settings = get_settings()


def create_citation_agent() -> Agent:
    """
    CitationAgent: Validates and formats citation metadata in the answer.

    Verifies that [Source N] references match actual retrieved chunks
    and formats citations with filename, page, and section information.
    """
    return Agent(
        role="Citation Validator",
        goal=(
            "Validate that all [Source N] references in the answer correspond to actual "
            "retrieved document chunks. Format citations with filename, page number, and "
            "section. Remove any unsupported claims."
        ),
        backstory=(
            "You are a meticulous fact-checker and citation specialist. "
            "You ensure that every claim in an answer is traceable to a specific "
            "source document, maintaining academic-level citation standards."
        ),
        verbose=False,
        allow_delegation=False,
        max_iter=2,
    )
