"""Tests for the security, logging and rate limiting middleware."""
import httpx
import pytest
from fastapi import FastAPI

from agent_loop.models.inference.api import app
from agent_loop.models.inference.middleware.security import (
    LoggingMiddleware,
    RateLimitingMiddleware,
    SecurityHeadersMiddleware,
)


def make_client(target: FastAPI, address: str = "192.0.2.200") -> httpx.AsyncClient:
    """HTTP client seen by the application as coming from `address`."""
    transport = httpx.ASGITransport(app=target, client=(address, 50000))
    return httpx.AsyncClient(transport=transport, base_url="http://test")


@pytest.fixture
def small_app() -> FastAPI:
    """Application with the same middleware stack and a limit low enough to reach."""
    small = FastAPI()
    small.add_middleware(RateLimitingMiddleware, requests_per_minute=3)
    small.add_middleware(SecurityHeadersMiddleware)
    small.add_middleware(LoggingMiddleware)
    
    @small.get("/hello")
    async def hello():
        return {"hello": "world"}
    
    @small.get("/health")
    async def health():
        return {"status": "healthy"}
    
    @small.get("/broken")
    async def broken():
        raise RuntimeError("database password is hunter2")
    
    return small


@pytest.mark.asyncio
async def test_api_answers_carry_security_headers(test_client):
    """The middleware is active on the real application, not only written."""
    response = await test_client.get("/")
    
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


@pytest.mark.asyncio
async def test_errors_can_be_traced(test_client):
    """An error and its header carry the same, unique correlation ID: it was "unknown"."""
    # Validation passes, the browser URL is refused before any network access
    payload = {"instruction": "Open http://127.0.0.1/", "use_ollama": False}
    first = await test_client.post("/agents/run-agent", json=payload)
    second = await test_client.post("/agents/run-agent", json=payload)
    
    assert first.status_code == 400
    assert first.json()["correlation_id"] == first.headers["X-Correlation-ID"]
    assert first.json()["correlation_id"] not in ("unknown", second.json()["correlation_id"])


@pytest.mark.asyncio
async def test_rate_limit_per_client(small_app):
    """The fourth request of a minute is refused, for that client only."""
    async with make_client(small_app, "192.0.2.201") as client:
        statuses = [(await client.get("/hello")).status_code for _ in range(3)]
        refused = await client.get("/hello")
        health = await client.get("/health")
    async with make_client(small_app, "192.0.2.202") as other_client:
        other = await other_client.get("/hello")
    
    assert statuses == [200, 200, 200]
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == "60"
    assert refused.json()["error"] == "Rate limit exceeded"
    assert refused.json()["correlation_id"] == refused.headers["X-Correlation-ID"]
    assert refused.headers["X-Frame-Options"] == "DENY"
    assert health.status_code == 200
    assert other.status_code == 200


@pytest.mark.asyncio
async def test_unhandled_error_does_not_leak(small_app):
    """The caller gets a correlation ID to report, not the exception."""
    async with make_client(small_app) as client:
        response = await client.get("/broken")
    
    assert response.status_code == 500
    assert "hunter2" not in response.text
    assert response.json()["correlation_id"] == response.headers["X-Correlation-ID"]


def test_api_documentation_can_load_its_assets():
    """Swagger UI comes from a CDN, which the default policy would block."""
    documented = FastAPI()
    documented.add_middleware(SecurityHeadersMiddleware)
    
    from fastapi.testclient import TestClient
    response = TestClient(documented).get("/docs")
    
    assert response.status_code == 200
    assert "Content-Security-Policy" not in response.headers
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_middleware_order():
    """Logging runs before the security headers, which run before the rate limit."""
    ours = [LoggingMiddleware, SecurityHeadersMiddleware, RateLimitingMiddleware]
    assert [m.cls for m in app.user_middleware if m.cls in ours] == ours
