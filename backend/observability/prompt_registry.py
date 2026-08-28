"""
Prompt Registry — Arize Phoenix PromptOps Integration
Stores, versions, and retrieves prompts from Arize Phoenix.
Falls back to hardcoded defaults if Phoenix is unavailable.
"""

from typing import Optional
import structlog
import httpx

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


# Default prompts — these are also pushed to Phoenix PromptOps on startup
DEFAULT_PROMPTS = {
    "synthesis_prompt": """You are a helpful AI assistant answering questions based on document excerpts.

CONVERSATION HISTORY:
{history}

RELEVANT DOCUMENT EXCERPTS:
{context}

USER QUESTION: {question}

Instructions:
- Answer based ONLY on the provided document excerpts
- Be precise and cite sources using [Source N] notation
- If the answer is not in the excerpts, clearly state this
- Structure long answers with clear sections
- Be concise but comprehensive

ANSWER:""",

    "rerank_prompt": """Rate how relevant the following passage is to the query on a scale of 0-10.
Only respond with a single integer.

Query: {query}
Passage: {passage}

Relevance Score (0-10):""",

    "router_prompt": """Analyse the following user query and classify it.

Query: {query}

Classify as one of:
- factual: Asks for specific facts or information
- analytical: Requires reasoning or comparison across multiple facts  
- conversational: General chitchat or greeting
- out_of_scope: Completely unrelated to documents

Respond with a JSON object:
{{
  "query_type": "factual|analytical|conversational|out_of_scope",
  "requires_context": true|false,
  "refined_query": "improved query optimized for retrieval",
  "reasoning": "brief explanation"
}}""",

    "citation_validation_prompt": """You are a citation validator. Review the answer and available sources.

AVAILABLE SOURCES:
{sources}

ANSWER:
{answer}

Instructions:
1. Verify each [Source N] reference matches an available source
2. Remove citations that don't have matching sources
3. Add a "## References" section listing all cited sources with filename and page
4. Keep the answer's content and structure intact

VALIDATED ANSWER:""",
}


class PromptRegistry:
    """
    Prompt lifecycle management via Arize Phoenix PromptOps.

    - On startup: pushes DEFAULT_PROMPTS to Phoenix
    - At inference time: fetches prompts by name from Phoenix
    - Fallback: returns hardcoded defaults if Phoenix is unreachable
    """

    def __init__(self):
        self.phoenix_base = f"http://{settings.phoenix_host}:{settings.phoenix_port}"
        self._cache: dict[str, str] = {}

    async def initialize_prompts(self) -> None:
        """
        Push all default prompts to Phoenix PromptOps on startup.
        This makes prompts visible and editable in the Phoenix UI.
        """
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                # Fast check if Phoenix is listening
                health_resp = await client.get(f"{self.phoenix_base}/healthz", timeout=0.8)
                if health_resp.status_code != 200:
                    logger.debug("Phoenix not healthy, skipping prompt sync")
                    return

                for name, template in DEFAULT_PROMPTS.items():
                    try:
                        payload = {
                            "name": name,
                            "description": f"Agentic RAG prompt: {name}",
                            "template": template,
                            "template_type": "STR",
                        }
                        resp = await client.post(
                            f"{self.phoenix_base}/v1/prompts",
                            json=payload,
                            timeout=1.0,
                        )
                        if resp.status_code in (200, 201, 409):
                            logger.debug("Prompt registered/updated in Phoenix", name=name)
                    except Exception:
                        pass
        except Exception as e:
            logger.debug("Phoenix prompt sync skipped (service offline)", error=str(e))

    async def get_prompt(self, name: str, fallback: str = None) -> str:
        """
        Retrieve a prompt template by name.

        Priority:
        1. In-memory cache
        2. Phoenix PromptOps API (if reachable)
        3. Hardcoded default
        4. Provided fallback string
        """
        # Check cache first
        if name in self._cache:
            return self._cache[name]

        # Try fetching from Phoenix with short timeout
        try:
            async with httpx.AsyncClient(timeout=1.0) as client:
                resp = await client.get(
                    f"{self.phoenix_base}/v1/prompts",
                    params={"name": name},
                    timeout=0.8,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    prompts = data.get("data", [])
                    if prompts:
                        template = prompts[0].get("template", "")
                        if template:
                            self._cache[name] = template
                            return template
        except Exception:
            pass

        # Fall back to defaults
        template = DEFAULT_PROMPTS.get(name) or fallback or "{query}"
        self._cache[name] = template
        return template

    def invalidate_cache(self, name: str = None) -> None:
        """Clear prompt cache (all or specific name)."""
        if name:
            self._cache.pop(name, None)
        else:
            self._cache.clear()
