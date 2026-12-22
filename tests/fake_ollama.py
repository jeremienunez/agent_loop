"""Fake Ollama server: the three endpoints the API uses, without any model.

Tests mount it with httpx.ASGITransport. To try the API by hand without a GPU:

    uvicorn tests.fake_ollama:app --port 11434

It proves the wiring, not the answers: it only repeats what it was asked.
"""
from typing import Any, Callable, Dict, List, Union

from fastapi import FastAPI, HTTPException, Request

MODEL = "gemma3n:e2b"


def repeat_prompt(payload: Dict[str, Any]) -> str:
    """Default answer: the prompt itself, so that a test can see what the model received."""
    return f"[fake model] {payload['prompt']}"


def create_fake_ollama(
    answer: Callable[[Dict[str, Any]], Union[str, int]] = repeat_prompt
) -> FastAPI:
    """Create a fake server.
    
    Args:
        answer: Receives the /api/generate payload; returns the text, or an HTTP error code
    """
    fake = FastAPI()
    fake.state.requests = []
    requests: List[Dict[str, Any]] = fake.state.requests
    
    @fake.get("/api/version")
    async def version() -> Dict[str, str]:
        return {"version": "0.0.0-fake"}
    
    @fake.get("/api/tags")
    async def tags() -> Dict[str, Any]:
        return {"models": [{"name": MODEL, "size": 0, "digest": "fake", "details": {}}]}
    
    @fake.post("/api/generate")
    async def generate(request: Request) -> Dict[str, Any]:
        payload = await request.json()
        requests.append(payload)
        if payload["model"] != MODEL:
            raise HTTPException(404, f"model '{payload['model']}' not found")
        result = answer(payload)
        if isinstance(result, int):
            raise HTTPException(result, "fake failure")
        return {"model": MODEL, "response": result, "done": True, "eval_count": 1, "eval_duration": 1}
    
    return fake


app = create_fake_ollama()
