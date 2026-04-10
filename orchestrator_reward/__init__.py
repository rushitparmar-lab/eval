"""
Orchestrator Reward Function System

A comprehensive system for evaluating orchestrator agent performance
with weighted composite scoring across four dimensions:
- Correctness (40%): Tool selection accuracy vs expected tools
- Efficiency (20%): Penalty for excessive tool usage
- Cost (20%): Penalty for high token consumption
- Quality (20%): Output formatting and completeness evaluation
"""

from .reward_calculator import CompositeRewardCalculator

__version__ = "1.0.0"
__all__ = ["CompositeRewardCalculator"]