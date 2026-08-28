"""
Test configuration and shared fixtures.
"""

import pytest


@pytest.fixture(autouse=True)
def set_test_env(monkeypatch):
    """Ensure test environment variables are set."""
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")

