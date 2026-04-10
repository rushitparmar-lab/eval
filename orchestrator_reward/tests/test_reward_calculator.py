"""Tests for the composite reward calculator."""

import unittest
import tempfile
import os
from orchestrator_reward.reward_calculator import (
    CompositeRewardCalculator, EvaluationInput, RewardResult
)
from orchestrator_reward.judges.mock_judge import MockJudge
from orchestrator_reward.cache_manager import CacheManager


class TestCompositeRewardCalculator(unittest.TestCase):
    """Test cases for composite reward calculator."""

    def setUp(self):
        """Set up test with mock judge and temporary cache."""
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
        self.temp_db.close()

        self.mock_judge = MockJudge(seed=42)  # Reproducible results
        self.cache_manager = CacheManager(self.temp_db.name)
        self.calculator = CompositeRewardCalculator(
            judge=self.mock_judge,
            cache_manager=self.cache_manager
        )

    def tearDown(self):
        """Clean up temporary database."""
        if os.path.exists(self.temp_db.name):
            os.unlink(self.temp_db.name)

    def test_evaluation_input_creation(self):
        """Test EvaluationInput creation."""
        eval_input = EvaluationInput(
            user_query="Test query",
            expected_tools=["tool1", "tool2"],
            actual_tools=["tool1", "tool3"],
            agent_output="Test output",
            token_cost=0.005,
            max_tools=5,
            max_cost=0.01
        )

        self.assertEqual(eval_input.user_query, "Test query")
        self.assertEqual(len(eval_input.expected_tools), 2)
        self.assertEqual(len(eval_input.actual_tools), 2)

    def test_basic_reward_calculation(self):
        """Test basic reward calculation with mock judge."""
        eval_input = EvaluationInput(
            user_query="Show sales data",
            expected_tools=["search", "filter", "format"],
            actual_tools=["search", "format"],
            agent_output="Here's your sales data: ...",
            token_cost=0.003,
            max_tools=5,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input)

        # Verify result structure
        self.assertIsInstance(result, RewardResult)
        self.assertTrue(0 <= result.final_score <= 10)

        # Check component scores
        self.assertTrue(0 <= result.component_scores.correctness <= 10)
        self.assertTrue(0 <= result.component_scores.efficiency <= 10)
        self.assertTrue(0 <= result.component_scores.cost <= 10)
        self.assertTrue(0 <= result.component_scores.quality <= 10)

        # Check explanations exist
        self.assertIsNotNone(result.component_scores.correctness_explanation)
        self.assertIsNotNone(result.component_scores.efficiency_explanation)
        self.assertIsNotNone(result.component_scores.cost_explanation)
        self.assertIsNotNone(result.component_scores.quality_explanation)

    def test_efficiency_scoring_calculation(self):
        """Test efficiency scoring in context."""
        eval_input = EvaluationInput(
            user_query="Test",
            expected_tools=["tool1"],
            actual_tools=["tool1", "tool2"],  # 2 tools used
            agent_output="Output",
            token_cost=0.001,
            max_tools=5,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input)

        # 2 tools out of 5: efficiency = 10 * (1 - 2/5) = 6.0
        self.assertEqual(result.component_scores.efficiency, 6.0)
        self.assertIn("2/5", result.component_scores.efficiency_explanation)

    def test_cost_scoring_calculation(self):
        """Test cost scoring in context."""
        eval_input = EvaluationInput(
            user_query="Test",
            expected_tools=["tool1"],
            actual_tools=["tool1"],
            agent_output="Output",
            token_cost=0.002,  # 0.002 out of 0.01
            max_tools=5,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input)

        # Cost = 10 * (1 - 0.002/0.01) = 8.0
        self.assertEqual(result.component_scores.cost, 8.0)
        self.assertIn("0.002/0.01", result.component_scores.cost_explanation)

    def test_weights_configuration(self):
        """Test custom weights configuration."""
        custom_weights = {
            "correctness": 0.5,
            "efficiency": 0.2,
            "cost": 0.1,
            "quality": 0.2
        }

        calculator = CompositeRewardCalculator(
            judge=self.mock_judge,
            cache_manager=self.cache_manager,
            weights=custom_weights
        )

        eval_input = EvaluationInput(
            user_query="Test",
            expected_tools=["tool1"],
            actual_tools=["tool1"],
            agent_output="Output",
            token_cost=0.005,
            max_tools=3,
            max_cost=0.01
        )

        result = calculator.calculate_reward(eval_input)
        self.assertEqual(result.weights, custom_weights)

    def test_invalid_weights(self):
        """Test invalid weights configuration."""
        invalid_weights = {
            "correctness": 0.3,
            "efficiency": 0.2,
            "cost": 0.2,
            "quality": 0.2  # Sum = 0.9, not 1.0
        }

        with self.assertRaises(ValueError):
            CompositeRewardCalculator(weights=invalid_weights)

    def test_caching_behavior(self):
        """Test that results are cached and retrieved properly."""
        eval_input = EvaluationInput(
            user_query="Cached test query",
            expected_tools=["tool1"],
            actual_tools=["tool1"],
            agent_output="Cached output",
            token_cost=0.001,
            max_tools=3,
            max_cost=0.01
        )

        # First calculation
        result1 = self.calculator.calculate_reward(eval_input)

        # Second calculation should use cache (same mock seed should give same result)
        result2 = self.calculator.calculate_reward(eval_input)

        # Results should be identical due to caching
        self.assertEqual(result1.component_scores.correctness, result2.component_scores.correctness)
        self.assertEqual(result1.component_scores.quality, result2.component_scores.quality)

    def test_result_serialization(self):
        """Test result serialization to dictionary."""
        eval_input = EvaluationInput(
            user_query="Serialization test",
            expected_tools=["tool1"],
            actual_tools=["tool1"],
            agent_output="Output",
            token_cost=0.002,
            max_tools=4,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input)
        result_dict = result.to_dict()

        # Check structure
        self.assertIn("final_score", result_dict)
        self.assertIn("component_scores", result_dict)
        self.assertIn("weights", result_dict)

        # Check component scores structure
        comp_scores = result_dict["component_scores"]
        for component in ["correctness", "efficiency", "cost", "quality"]:
            self.assertIn(component, comp_scores)
            self.assertIn("score", comp_scores[component])
            self.assertIn("explanation", comp_scores[component])

    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Zero tools used
        eval_input_zero_tools = EvaluationInput(
            user_query="Zero tools test",
            expected_tools=["tool1"],
            actual_tools=[],
            agent_output="Output",
            token_cost=0.001,
            max_tools=3,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input_zero_tools)
        self.assertEqual(result.component_scores.efficiency, 10.0)  # Perfect efficiency

        # Maximum tools used
        eval_input_max_tools = EvaluationInput(
            user_query="Max tools test",
            expected_tools=["tool1"],
            actual_tools=["tool1", "tool2", "tool3"],
            agent_output="Output",
            token_cost=0.001,
            max_tools=3,
            max_cost=0.01
        )

        result = self.calculator.calculate_reward(eval_input_max_tools)
        self.assertEqual(result.component_scores.efficiency, 0.0)  # Worst efficiency


if __name__ == '__main__':
    unittest.main()