"""End-to-end tests of the agent: API -> browser tool -> model, on a fake Ollama."""
import socket
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio

from agent_loop.agent.plugins.browser_tool import BrowserTool
from agent_loop.models.core.settings import Settings
from agent_loop.models.inference.api import app
from agent_loop.models.inference.services.dependencies import get_ollama_service
from agent_loop.models.inference.services.ollama import OllamaService
from agent_loop.models.inference.services.url_guard import BlockedURLError, ensure_public_url

from .fake_ollama import create_fake_ollama

PAGE = {"title": "Example Domain", "content": "Hello from the page", "url": "https://example.com/"}


@pytest.fixture
def fake_ollama():
    """The fake model server; its state.requests lists what the model was asked."""
    return create_fake_ollama()


@pytest_asyncio.fixture
async def api(test_client, fake_ollama):
    """API client whose Ollama service talks to the fake server."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_ollama)) as ollama_client:
        service = OllamaService(base_url="http://ollama", http_client=ollama_client)
        app.dependency_overrides[get_ollama_service] = lambda: service
        yield test_client
        app.dependency_overrides.pop(get_ollama_service)


@pytest.fixture
def opened_page():
    """Replace the network part of the browser tool."""
    with patch.object(BrowserTool, "__call__", new=AsyncMock(return_value=PAGE)) as browse:
        yield browse


@pytest.mark.asyncio
async def test_run_answers_with_the_model(api, fake_ollama):
    """/agents/run returns the model's answer: it used to return "[Stub] Answer 1"."""
    response = await api.post("/agents/run", json={"instruction": "What is 2+2?"})
    
    assert response.status_code == 200
    assert response.json()["answer"] == "[fake model] What is 2+2?"
    assert len(fake_ollama.state.requests) == 1


@pytest.mark.asyncio
async def test_run_with_groupthink_votes_between_runs(api, fake_ollama):
    """use_groupthink runs the model several times."""
    response = await api.post(
        "/agents/run", json={"instruction": "What is 2+2?", "use_groupthink": True}
    )
    
    assert response.status_code == 200
    assert "Stub" not in response.json()["answer"]
    assert len(fake_ollama.state.requests) == Settings().groupthink_runs


@pytest.mark.asyncio
async def test_run_without_ollama_is_a_503(test_client):
    """A missing model is an error, not a made-up answer."""
    service = OllamaService(base_url="http://127.0.0.1:1", http_client=httpx.AsyncClient())
    app.dependency_overrides[get_ollama_service] = lambda: service
    try:
        response = await test_client.post("/agents/run", json={"instruction": "Hello"})
    finally:
        app.dependency_overrides.pop(get_ollama_service)
        await service.http_client.aclose()
    
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_system_prompt_uses_the_ollama_field(api, fake_ollama):
    """The model's own chat template applies: no hand-written <|system|> markers."""
    await api.post(
        "/agents/run-agent", json={"instruction": "Hi", "system_prompt": "Answer in French."}
    )
    
    request = fake_ollama.state.requests[0]
    assert request["system"] == "Answer in French."
    assert request["prompt"] == "Hi"


@pytest.mark.asyncio
async def test_open_url_gives_the_page_to_the_model(api, fake_ollama, opened_page):
    """The documented example: the model answers from the page, not from the URL alone."""
    response = await api.post(
        "/agents/run-agent",
        json={"instruction": "Open https://example.com, and return the title"}
    )
    
    body = response.json()
    assert body["success"] is True
    assert body["result"]["enhanced_context"] is True
    assert body["result"]["page"] == {"title": "Example Domain", "url": "https://example.com/"}
    opened_page.assert_awaited_once_with(url="https://example.com", screenshot=False)
    prompt = fake_ollama.state.requests[0]["prompt"]
    assert "Title: Example Domain" in prompt
    assert "Hello from the page" in prompt


@pytest.mark.asyncio
async def test_open_url_without_the_model(api, fake_ollama, opened_page):
    """use_ollama=false returns the page as the tool read it."""
    response = await api.post(
        "/agents/run-agent",
        json={"instruction": "open www.example.com", "use_ollama": False}
    )
    
    body = response.json()
    assert body["success"] is True
    assert body["model_used"] == "browser_tool"
    assert body["result"] == PAGE
    opened_page.assert_awaited_once_with(url="https://www.example.com", screenshot=True)
    assert fake_ollama.state.requests == []


@pytest.mark.asyncio
async def test_unreachable_page_is_not_invented(api, fake_ollama):
    """When the page cannot be opened, the model is not asked to guess it."""
    failure = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
    with patch.object(BrowserTool, "__call__", new=failure):
        response = await api.post(
            "/agents/run-agent", json={"instruction": "Open https://example.com"}
        )
    
    body = response.json()
    assert body["success"] is False
    assert "Could not open https://example.com" in body["error"]
    assert fake_ollama.state.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/metrics",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://10.0.0.5/",
    "http://169.254.169.254/latest/meta-data/",
])
async def test_api_refuses_internal_urls(api, fake_ollama, url):
    """API callers cannot use the server to read its own network."""
    response = await api.post("/agents/run-agent", json={"instruction": f"Open {url}"})
    
    assert response.status_code == 400
    assert "not on the public internet" in response.json()["error"]
    assert fake_ollama.state.requests == []


@pytest.mark.asyncio
async def test_guard_checks_what_the_name_resolves_to():
    """A public-looking name pointing to a private address is refused, a public one is not."""
    def resolve_to(address):
        return patch(
            "asyncio.base_events.BaseEventLoop.getaddrinfo",
            new=AsyncMock(return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))])
        )
    
    with resolve_to("192.168.1.10"), pytest.raises(BlockedURLError):
        await ensure_public_url("https://rebind.example.com/")
    with resolve_to("93.184.216.34"):
        await ensure_public_url("https://example.com/")
    for url in ("file:///etc/passwd", "ftp://example.com/", "https://"):
        with pytest.raises(BlockedURLError):
            await ensure_public_url(url)


@pytest.mark.asyncio
async def test_browser_tool_checks_redirects():
    """The guard sees every hop: a public page cannot redirect to an internal one."""
    seen = []
    
    async def guard(url):
        seen.append(url)
        if "internal" in url:
            raise BlockedURLError(url)
    
    def redirect(request):
        return httpx.Response(302, headers={"location": "http://internal/secret"})
    
    real_client = httpx.AsyncClient
    with patch.dict("sys.modules", {"playwright.async_api": None}), patch(
        "httpx.AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(redirect), **kwargs)
    ):
        with pytest.raises(BlockedURLError):
            await BrowserTool(url_guard=guard)("https://public.example/")
    
    assert seen[-1] == "http://internal/secret"


@pytest.mark.asyncio
async def test_browser_tool_without_an_installed_browser():
    """`pip install playwright` alone has no Chromium: the tool falls back to HTTP."""
    tool = BrowserTool()
    missing = AsyncMock(side_effect=RuntimeError("BrowserType.launch: Executable doesn't exist"))
    with patch.object(tool, "_browse_with_playwright", missing), patch.object(
        tool, "_browse_with_httpx", AsyncMock(return_value=PAGE)
    ), patch("importlib.import_module"):
        assert await tool("https://example.com") == PAGE


def test_ollama_address_comes_from_the_environment(monkeypatch):
    """The docker-compose files set OLLAMA_BASE_URL: the API used to ignore it."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma3n:e4b")
    
    settings = Settings()
    assert settings.ollama_base_url == "http://ollama:11434"
    assert settings.ollama_model == "gemma3n:e4b"
