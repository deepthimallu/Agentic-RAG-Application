"""
Arize Phoenix Tracing Setup
Initializes OpenInference instrumentation for LlamaIndex and CrewAI.
All inference calls are traced and visible in the Phoenix UI.
"""

import structlog
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

_tracer_provider: TracerProvider = None


def setup_phoenix_tracing() -> TracerProvider:
    """
    Configure OpenTelemetry tracing with Arize Phoenix as the backend.

    Instruments:
    - LlamaIndex (all retrieval + LLM calls)
    - CrewAI (all agent tasks)
    - Custom spans for ingestion pipeline

    Traces are viewable at: http://localhost:6006
    """
    global _tracer_provider

    if _tracer_provider is not None:
        return _tracer_provider

    # Create OTLP exporter pointing to Phoenix
    otlp_exporter = OTLPSpanExporter(
        endpoint=settings.phoenix_collector_endpoint,
        insecure=True,
    )

    # Build tracer provider with resource metadata
    resource = Resource.create({
        "service.name": "agentic-rag-backend",
        "service.version": settings.app_version,
        "deployment.environment": settings.app_env,
    })

    _tracer_provider = TracerProvider(resource=resource)
    _tracer_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

    # Set as global tracer provider
    trace.set_tracer_provider(_tracer_provider)

    # Instrument LlamaIndex
    try:
        from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
        LlamaIndexInstrumentor().instrument(tracer_provider=_tracer_provider)
        logger.info("LlamaIndex instrumented with Phoenix tracing")
    except Exception as e:
        logger.warning("LlamaIndex instrumentation failed", error=str(e))

    # Instrument CrewAI
    try:
        from openinference.instrumentation.crewai import CrewAIInstrumentor
        CrewAIInstrumentor().instrument(tracer_provider=_tracer_provider)
        logger.info("CrewAI instrumented with Phoenix tracing")
    except Exception as e:
        logger.warning("CrewAI instrumentation failed", error=str(e))

    logger.info(
        "Arize Phoenix tracing configured",
        endpoint=settings.phoenix_collector_endpoint,
        ui=f"http://{settings.phoenix_host}:{settings.phoenix_port}",
    )

    return _tracer_provider


def get_tracer(name: str = "agentic-rag"):
    """Get a named tracer for manual span creation."""
    return trace.get_tracer(name)
