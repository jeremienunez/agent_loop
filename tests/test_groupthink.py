"""Tests for groupthink inference module."""

import httpx
import pytest
from fastapi import HTTPException

from agent_loop.models.inference.groupthink import generate, vote
from agent_loop.models.inference.services.ollama import OllamaService

from .fake_ollama import create_fake_ollama


async def run_groupthink(answer, instruction="Test instruction", **kwargs):
    """Run generate() against a fake Ollama; return the answer and the requests it received."""
    fake = create_fake_ollama(answer)
    transport = httpx.ASGITransport(app=fake)
    async with httpx.AsyncClient(transport=transport) as client:
        service = OllamaService(base_url="http://ollama", http_client=client)
        result = await generate(service, instruction, **kwargs)
    return result, fake.state.requests


class TestVote:
    """Test cases for the KL-based vote."""

    def test_vote_picks_the_consensus(self):
        """The answer closest to the others wins, wherever it stands and whatever its length."""
        answers = [
            "Bananas are yellow and grow in very long bunches on tropical plants",
            "The capital of France is Paris",
            "The capital of France is Paris indeed",
            "The capital is Paris",
        ]
        
        assert vote(answers) in answers[1:]
        assert vote(answers[::-1]) in answers[1:]

    def test_vote_ignores_case_and_punctuation(self):
        """Same words, same distribution: the first of two equal answers is kept."""
        assert vote(["Paris.", "paris", "Rome"]) == "Paris."

    def test_vote_with_empty_answers(self):
        """An empty answer never beats answers that agree."""
        assert vote(["", "Paris it is", "Paris it is"]) == "Paris it is"
        assert vote(["", ""]) == ""

    def test_vote_without_answers(self):
        """There is nothing to choose from."""
        with pytest.raises(ValueError):
            vote([])

    @pytest.mark.benchmark
    def test_vote_performance(self, benchmark):
        """Benchmark the vote on eight 1000-word answers (TST007)."""
        answers = [" ".join(f"word{(i * j) % 400}" for j in range(1000)) for i in range(1, 9)]
        assert benchmark(vote, answers) in answers


class TestGroupthink:
    """Test cases for groupthink module following TST001 pattern."""

    @pytest.mark.asyncio
    async def test_generate_basic_functionality(self):
        """The model is really called, four times by default, at different temperatures."""
        result, requests = await run_groupthink(lambda payload: f"About: {payload['prompt']}")
        
        assert result == "About: Test instruction"
        assert len(requests) == 4
        temperatures = [request["options"]["temperature"] for request in requests]
        assert sorted(temperatures) == pytest.approx([0.3, 0.5, 0.7, 0.9])

    @pytest.mark.asyncio
    async def test_generate_with_single_thread(self):
        """One run: no vote, and the service keeps its own temperature."""
        result, requests = await run_groupthink(lambda payload: "Only answer", n_threads=1)
        
        assert result == "Only answer"
        assert [request["options"]["temperature"] for request in requests] == [0.7]

    @pytest.mark.asyncio
    async def test_generate_with_zero_threads(self):
        """Test generate function with zero threads."""
        with pytest.raises(ValueError):
            await run_groupthink(lambda payload: "Never asked", n_threads=0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("n_threads", [1, 2, 4, 8])
    async def test_generate_thread_scaling(self, n_threads):
        """Test generate function with different thread counts."""
        result, requests = await run_groupthink(lambda payload: "Answer", n_threads=n_threads)
        
        assert result == "Answer"
        assert len(requests) == n_threads

    @pytest.mark.asyncio
    async def test_generate_outlier_is_voted_out(self):
        """The run that disagrees with the others is not returned."""
        def answer(payload):
            hot = payload["options"]["temperature"] > 0.8
            return "Completely unrelated rambling" if hot else "The answer is 4"
        
        result, _ = await run_groupthink(answer)
        assert result == "The answer is 4"

    @pytest.mark.asyncio
    async def test_generate_survives_a_failed_run(self):
        """One failed run out of four does not fail the request."""
        def answer(payload):
            return 500 if payload["options"]["temperature"] > 0.8 else "The answer is 4"
        
        result, requests = await run_groupthink(answer)
        assert result == "The answer is 4"
        assert len(requests) == 4

    @pytest.mark.asyncio
    async def test_generate_reports_the_error_when_every_run_fails(self):
        """Without any answer the error of the model comes out."""
        with pytest.raises(HTTPException) as error:
            await run_groupthink(lambda payload: 500)
        assert error.value.status_code == 502

    @pytest.mark.asyncio
    async def test_generate_long_instruction(self):
        """Test generate function with long instruction."""
        instruction = "A" * 1000  # Very long instruction
        
        _, requests = await run_groupthink(lambda payload: "Read", instruction)
        assert all(request["prompt"] == instruction for request in requests)
