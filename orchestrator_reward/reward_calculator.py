"""Main composite reward calculator for orchestrator agent evaluation."""

from typing import Dict, List, Optional
import json
from dataclasses import dataclass

from .judges.base_judge import BaseJudge, JudgeResult
from .judges.mock_judge import MockJudge
from .scoring.efficiency import calculate_efficiency_score
from .scoring.cost import calculate_cost_score
from .cache_manager import CacheManager


@dataclass
class EvaluationInput:
    """Input data for orchestrator evaluation."""
    user_query: str
    expected_tools: List[str]
    actual_tools: List[str]
    agent_output: str
    token_cost: float
    max_tools: int
    max_cost: float


@dataclass
class ComponentScores:
    """Individual component scores with explanations."""
    correctness: float
    correctness_explanation: str
    efficiency: float
    efficiency_explanation: str
    cost: float
    cost_explanation: str
    quality: float
    quality_explanation: str


@dataclass
class RewardResult:
    """Final composite reward result."""
    final_score: float
    component_scores: ComponentScores
    weights: Dict[str, float]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "final_score": self.final_score,
            "component_scores": {
                "correctness": {
                    "score": self.component_scores.correctness,
                    "explanation": self.component_scores.correctness_explanation
                },
                "efficiency": {
                    "score": self.component_scores.efficiency,
                    "explanation": self.component_scores.efficiency_explanation
                },
                "cost": {
                    "score": self.component_scores.cost,
                    "explanation": self.component_scores.cost_explanation
                },
                "quality": {
                    "score": self.component_scores.quality,
                    "explanation": self.component_scores.quality_explanation
                }
            },
            "weights": self.weights
        }


class CompositeRewardCalculator:
    """Main calculator for composite reward scoring."""

    def __init__(
        self,
        judge: Optional[BaseJudge] = None,
        cache_manager: Optional[CacheManager] = None,
        weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize composite reward calculator.

        Args:
            judge: Judge implementation (defaults to MockJudge)
            cache_manager: Cache manager (defaults to new CacheManager)
            weights: Component weights (defaults to specified weights)
        """
        self.judge = judge or MockJudge()
        self.cache_manager = cache_manager or CacheManager()
        self.weights = weights or {
            "correctness": 0.4,
            "efficiency": 0.2,
            "cost": 0.2,
            "quality": 0.2
        }

        # Validate weights
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("Weights must sum to 1.0")

    def calculate_reward(self, evaluation_input: EvaluationInput) -> RewardResult:
        """
        Calculate composite reward score.

        Args:
            evaluation_input: Input data for evaluation

        Returns:
            RewardResult with final score and component breakdowns
        """
        # Calculate correctness score (with caching)
        correctness_result = self._get_correctness_score(evaluation_input)

        # Calculate efficiency score
        efficiency_score = calculate_efficiency_score(
            len(evaluation_input.actual_tools),
            evaluation_input.max_tools
        )
        efficiency_explanation = f"Used {len(evaluation_input.actual_tools)}/{evaluation_input.max_tools} tools"

        # Calculate cost score
        cost_score = calculate_cost_score(
            evaluation_input.token_cost,
            evaluation_input.max_cost
        )
        cost_explanation = f"Cost {evaluation_input.token_cost}/{evaluation_input.max_cost}"

        # Calculate quality score (with caching)
        quality_result = self._get_quality_score(evaluation_input)

        # Create component scores
        component_scores = ComponentScores(
            correctness=correctness_result.score,
            correctness_explanation=correctness_result.explanation,
            efficiency=efficiency_score,
            efficiency_explanation=efficiency_explanation,
            cost=cost_score,
            cost_explanation=cost_explanation,
            quality=quality_result.score,
            quality_explanation=quality_result.explanation
        )

        # Calculate weighted final score
        final_score = (
            correctness_result.score * self.weights["correctness"] +
            efficiency_score * self.weights["efficiency"] +
            cost_score * self.weights["cost"] +
            quality_result.score * self.weights["quality"]
        )

        return RewardResult(
            final_score=final_score,
            component_scores=component_scores,
            weights=self.weights
        )

    def _get_correctness_score(self, evaluation_input: EvaluationInput) -> JudgeResult:
        """Get correctness score with caching."""
        additional_context = json.dumps(evaluation_input.expected_tools, sort_keys=True)

        # Check cache first
        cached_result = self.cache_manager.get_cached_result(
            evaluation_input.user_query,
            evaluation_input.agent_output,
            "correctness",
            additional_context
        )

        if cached_result:
            return JudgeResult(cached_result[0], cached_result[1])

        # Evaluate with judge
        result = self.judge.evaluate_correctness(
            evaluation_input.user_query,
            evaluation_input.expected_tools,
            evaluation_input.actual_tools,
            evaluation_input.agent_output
        )

        # Cache the result
        self.cache_manager.cache_result(
            evaluation_input.user_query,
            evaluation_input.agent_output,
            "correctness",
            result.score,
            result.explanation,
            additional_context
        )

        return result

    def _get_quality_score(self, evaluation_input: EvaluationInput) -> JudgeResult:
        """Get quality score with caching."""
        # Check cache first
        cached_result = self.cache_manager.get_cached_result(
            evaluation_input.user_query,
            evaluation_input.agent_output,
            "quality"
        )

        if cached_result:
            return JudgeResult(cached_result[0], cached_result[1])

        # Evaluate with judge
        result = self.judge.evaluate_quality(
            evaluation_input.user_query,
            evaluation_input.agent_output
        )

        # Cache the result
        self.cache_manager.cache_result(
            evaluation_input.user_query,
            evaluation_input.agent_output,
            "quality",
            result.score,
            result.explanation
        )

        return result