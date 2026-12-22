"""GroupThink inference: several model runs, one answer chosen by KL-based voting.

The model is called `n_threads` times in parallel at different temperatures. Each
answer becomes a word distribution, and the answer closest to all the others
(lowest mean KL divergence) wins: the consensus, not the longest or the first.
"""
import asyncio
import math
import re
from collections import Counter
from typing import List, Optional

import structlog

from .services.ollama import OllamaService

logger = structlog.get_logger(__name__)

# Temperatures around the service default, so that the runs do not all agree by construction
MIN_TEMPERATURE = 0.3
MAX_TEMPERATURE = 0.9

# Pseudo-count of every word: low enough not to make short answers look close to all others
SMOOTHING = 0.1


def _word_counts(answer: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", answer.lower()))


def _kl_divergence(p: Counter[str], q: Counter[str], vocabulary_size: int) -> float:
    """KL(p || q), smoothed over the vocabulary shared by all answers."""
    p_total = sum(p.values()) + SMOOTHING * vocabulary_size
    q_total = sum(q.values()) + SMOOTHING * vocabulary_size
    divergence = 0.0
    for word in p.keys() | q.keys():
        p_word = (p[word] + SMOOTHING) / p_total
        q_word = (q[word] + SMOOTHING) / q_total
        divergence += p_word * math.log(p_word / q_word)
    # Words absent from both answers all carry the same smoothed probability
    unseen = vocabulary_size - len(p.keys() | q.keys())
    return divergence + unseen * SMOOTHING / p_total * math.log(q_total / p_total)


def vote(answers: List[str]) -> str:
    """Return the answer with the lowest mean KL divergence to the other answers.
    
    Args:
        answers: Candidate answers, at least one
        
    Returns:
        The consensus answer; the first one on a tie. An answer without any word is only
        returned if all of them are
        
    Raises:
        ValueError: If there is no answer to choose from
    """
    if not answers:
        raise ValueError("vote() needs at least one answer")
    
    answers = [answer for answer in answers if _word_counts(answer)] or answers[:1]
    counts = [_word_counts(answer) for answer in answers]
    vocabulary_size = len(set().union(*counts))
    
    def distance_to_others(index: int) -> float:
        return sum(
            _kl_divergence(counts[index], other, vocabulary_size)
            for position, other in enumerate(counts) if position != index
        )
    
    return answers[min(range(len(answers)), key=distance_to_others)]


async def generate(
    ollama_service: OllamaService,
    instruction: str,
    n_threads: int = 4,
    system_prompt: Optional[str] = None
) -> str:
    """Return an answer aggregated from several model runs.
    
    Args:
        ollama_service: Service that runs the model
        instruction: User instruction
        n_threads: Number of parallel runs
        system_prompt: Optional system prompt
        
    Returns:
        The answer chosen by the vote
        
    Raises:
        ValueError: If n_threads is lower than 1
        HTTPException: If every run fails (the error of the first one)
    """
    if n_threads < 1:
        raise ValueError("n_threads must be at least 1")
    
    if n_threads == 1:
        return await ollama_service.generate(prompt=instruction, system_prompt=system_prompt)
    
    step = (MAX_TEMPERATURE - MIN_TEMPERATURE) / (n_threads - 1)
    results = await asyncio.gather(
        *(
            ollama_service.generate(
                prompt=instruction,
                system_prompt=system_prompt,
                temperature=MIN_TEMPERATURE + step * run
            )
            for run in range(n_threads)
        ),
        return_exceptions=True
    )
    
    answers = [result for result in results if isinstance(result, str)]
    failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        logger.warning(f"GroupThink: {len(failures)} of {n_threads} runs failed: {failures[0]}")
    if not answers:
        raise failures[0]
    
    return vote(answers)
