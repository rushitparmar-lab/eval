"""Base abstract class for all judge implementations."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Tuple


class JudgeResult:
    """Container for judge evaluation results."""

    def __init__(self, score: float, explanation: str):
        """
        Initialize judge result.

        Args:
            score: Numerical score between 0.0 and 10.0
            explanation: Short explanation of the scoring rationale
        """
        if not 0.0 <= score <= 10.0:
            raise ValueError(f"Score must be between 0.0 and 10.0, got {score}")

        self.score = score
        self.explanation = explanation

    def __repr__(self) -> str:
        return f"JudgeResult(score={self.score}, explanation='{self.explanation}')"


class BaseJudge(ABC):
    """Abstract base class for all judge implementations."""

    @abstractmethod
    def evaluate_correctness(
        self,
        user_query: str,
        expected_tools: List[str],
        actual_tools: List[str],
        agent_output: str
    ) -> JudgeResult:
        """
        Evaluate correctness of tool selection.

        Args:
            user_query: Original user query
            expected_tools: Reference tools that should have been used
            actual_tools: Tools actually selected by the agent
            agent_output: Final output provided to user

        Returns:
            JudgeResult with score 0-10 and explanation
        """
        pass

    @abstractmethod
    def evaluate_quality(
        self,
        user_query: str,
        agent_output: str
    ) -> JudgeResult:
        """
        Evaluate quality of the final output.

        Args:
            user_query: Original user query
            agent_output: Final output provided to user

        Returns:
            JudgeResult with score 0-10 and explanation
        """
        pass