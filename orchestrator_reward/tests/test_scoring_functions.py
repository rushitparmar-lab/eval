"""Tests for efficiency and cost scoring functions."""

import unittest
from orchestrator_reward.scoring.efficiency import calculate_efficiency_score
from orchestrator_reward.scoring.cost import calculate_cost_score


class TestEfficiencyScoring(unittest.TestCase):
    """Test cases for efficiency scoring function."""

    def test_perfect_efficiency(self):
        """Test perfect efficiency (0 tools used)."""
        score = calculate_efficiency_score(0, 5)
        self.assertEqual(score, 10.0)

    def test_worst_efficiency(self):
        """Test worst efficiency (max tools used)."""
        score = calculate_efficiency_score(5, 5)
        self.assertEqual(score, 0.0)

    def test_middle_efficiency(self):
        """Test middle efficiency."""
        score = calculate_efficiency_score(2, 5)
        self.assertEqual(score, 6.0)

    def test_efficiency_exceeding_max(self):
        """Test efficiency when tools exceed max (should clamp)."""
        score = calculate_efficiency_score(7, 5)
        self.assertEqual(score, 0.0)

    def test_efficiency_edge_cases(self):
        """Test edge cases for efficiency scoring."""
        # Single tool allowed
        self.assertEqual(calculate_efficiency_score(0, 1), 10.0)
        self.assertEqual(calculate_efficiency_score(1, 1), 0.0)

        # Large numbers
        self.assertEqual(calculate_efficiency_score(50, 100), 5.0)

    def test_efficiency_invalid_inputs(self):
        """Test invalid inputs for efficiency scoring."""
        with self.assertRaises(ValueError):
            calculate_efficiency_score(2, 0)  # max_tools must be positive

        with self.assertRaises(ValueError):
            calculate_efficiency_score(-1, 5)  # tools_used cannot be negative


class TestCostScoring(unittest.TestCase):
    """Test cases for cost scoring function."""

    def test_perfect_cost_efficiency(self):
        """Test perfect cost efficiency (0 cost)."""
        score = calculate_cost_score(0.0, 0.01)
        self.assertEqual(score, 10.0)

    def test_worst_cost_efficiency(self):
        """Test worst cost efficiency (max cost)."""
        score = calculate_cost_score(0.01, 0.01)
        self.assertEqual(score, 0.0)

    def test_middle_cost_efficiency(self):
        """Test middle cost efficiency."""
        score = calculate_cost_score(0.002, 0.01)
        self.assertEqual(score, 8.0)

    def test_cost_exceeding_max(self):
        """Test cost when actual exceeds max (should clamp)."""
        score = calculate_cost_score(0.02, 0.01)
        self.assertEqual(score, 0.0)

    def test_cost_edge_cases(self):
        """Test edge cases for cost scoring."""
        # Very small costs
        score = calculate_cost_score(0.0001, 0.001)
        self.assertEqual(score, 9.0)

        # Equal costs
        score = calculate_cost_score(0.005, 0.005)
        self.assertEqual(score, 0.0)

    def test_cost_invalid_inputs(self):
        """Test invalid inputs for cost scoring."""
        with self.assertRaises(ValueError):
            calculate_cost_score(0.01, 0.0)  # max_cost must be positive

        with self.assertRaises(ValueError):
            calculate_cost_score(-0.001, 0.01)  # actual_cost cannot be negative


if __name__ == '__main__':
    unittest.main()