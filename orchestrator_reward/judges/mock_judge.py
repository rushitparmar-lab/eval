"""Mock judge implementation for testing and validation."""

import random
from typing import List

from .base_judge import BaseJudge, JudgeResult


class MockJudge(BaseJudge):
    """Mock judge that returns random scores for testing purposes."""

    def __init__(self, seed: int = None):
        """
        Initialize mock judge with optional random seed.

        Args:
            seed: Random seed for reproducible results (optional)
        """
        if seed is not None:
            random.seed(seed)

    def evaluate_correctness(
        self,
        user_query: str,
        expected_tools: List[str],
        actual_tools: List[str],
        agent_output: str
    ) -> JudgeResult:
        """
        Mock correctness evaluation with random score.

        Returns random score between 0-10 with generic explanation.
        """
        score = random.uniform(0.0, 10.0)
        explanation = f"Mock correctness: {len(actual_tools)} tools used vs {len(expected_tools)} expected"

        return JudgeResult(score=score, explanation=explanation)

    def evaluate_quality(
        self,
        user_query: str,
        agent_output: str
    ) -> JudgeResult:
        """
        Mock quality evaluation with random score.

        Returns random score between 0-10 with generic explanation.
        """
        score = random.uniform(0.0, 10.0)
        explanation = f"Mock quality: output length {len(agent_output)} chars"

        return JudgeResult(score=score, explanation=explanation)