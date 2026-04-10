"""
Example usage of the Orchestrator Reward System.

Demonstrates basic usage with mock judges and shows how to integrate
with real LLM judges using multiple providers.
"""

import json
from orchestrator_reward import CompositeRewardCalculator
from orchestrator_reward.reward_calculator import EvaluationInput
from orchestrator_reward.judges.mock_judge import MockJudge
from orchestrator_reward.judges.llm_judge import create_llm_judge
from orchestrator_reward.cache_manager import CacheManager
from orchestrator_reward.tool_registry import ToolRegistry


def demo_with_mock_judge():
    """Demonstrate basic usage with mock judge."""
    print("=== Demo with Mock Judge ===")

    # Initialize calculator with mock judge
    calculator = CompositeRewardCalculator(judge=MockJudge(seed=42))

    # Example evaluation input
    eval_input = EvaluationInput(
        user_query="Show me Q3 sales data for the electronics category",
        expected_tools=["search_tool", "filter_tool", "summarize_tool"],
        actual_tools=["search_tool", "search_tool", "format_tool"],  # Some issues here
        agent_output="Here's your Q3 electronics sales data:\n\nTotal Sales: $1.2M\nTop Products: Laptops, Phones\nGrowth: +15% vs Q2",
        token_cost=0.003,  # Cost 0.003 out of max 0.01
        max_tools=5,       # Used 3 out of max 5 tools
        max_cost=0.01
    )

    # Calculate reward
    result = calculator.calculate_reward(eval_input)

    # Print results
    print(f"Final Score: {result.final_score:.2f}/10")
    print("\nComponent Scores:")
    print(f"  Correctness: {result.component_scores.correctness:.2f}/10")
    print(f"    Explanation: {result.component_scores.correctness_explanation}")
    print(f"  Efficiency:  {result.component_scores.efficiency:.2f}/10")
    print(f"    Explanation: {result.component_scores.efficiency_explanation}")
    print(f"  Cost:        {result.component_scores.cost:.2f}/10")
    print(f"    Explanation: {result.component_scores.cost_explanation}")
    print(f"  Quality:     {result.component_scores.quality:.2f}/10")
    print(f"    Explanation: {result.component_scores.quality_explanation}")

    print(f"\nWeights: {result.weights}")

    # Show JSON serialization
    result_json = json.dumps(result.to_dict(), indent=2)
    print(f"\nJSON Output:\n{result_json}")


def demo_with_tool_registry():
    """Demonstrate tool registry functionality."""
    print("\n=== Demo with Tool Registry ===")

    # Create sample tool registry data
    tool_data = {
        "search_tool": {
            "name": "search_tool",
            "description": "Searches database for information based on queries",
            "category": "data"
        },
        "filter_tool": {
            "name": "filter_tool",
            "description": "Filters data based on specified criteria",
            "category": "data"
        },
        "summarize_tool": {
            "name": "summarize_tool",
            "description": "Creates summaries of data in various formats",
            "category": "output"
        },
        "format_tool": {
            "name": "format_tool",
            "description": "Formats data for presentation",
            "category": "output"
        }
    }

    # Load tool registry
    registry = ToolRegistry()
    registry.load_from_dict(tool_data)

    # Show registry stats
    stats = registry.get_registry_stats()
    print(f"Tool Registry Stats: {stats}")

    # Validate tools from evaluation
    expected_tools = ["search_tool", "filter_tool", "summarize_tool"]
    actual_tools = ["search_tool", "search_tool", "format_tool", "unknown_tool"]

    expected_validation = registry.validate_tools(expected_tools)
    actual_validation = registry.validate_tools(actual_tools)

    print(f"\nExpected tools validation: {expected_validation}")
    print(f"Actual tools validation: {actual_validation}")

    # Show tools by category
    data_tools = registry.get_tools_by_category("data")
    output_tools = registry.get_tools_by_category("output")

    print(f"\nData tools: {[tool.name for tool in data_tools]}")
    print(f"Output tools: {[tool.name for tool in output_tools]}")


def demo_cache_functionality():
    """Demonstrate cache functionality."""
    print("\n=== Demo with Cache Functionality ===")

    # Initialize with cache
    cache_manager = CacheManager("demo_cache.db")
    calculator = CompositeRewardCalculator(
        judge=MockJudge(seed=123),
        cache_manager=cache_manager
    )

    eval_input = EvaluationInput(
        user_query="Analyze customer feedback trends",
        expected_tools=["sentiment_tool", "trend_tool"],
        actual_tools=["sentiment_tool", "visualization_tool"],
        agent_output="Customer satisfaction has improved 12% this quarter...",
        token_cost=0.004,
        max_tools=4,
        max_cost=0.008
    )

    # First calculation (will cache results)
    print("First calculation (caching results)...")
    result1 = calculator.calculate_reward(eval_input)

    # Second calculation (should use cache)
    print("Second calculation (using cache)...")
    result2 = calculator.calculate_reward(eval_input)

    print(f"Results identical: {result1.final_score == result2.final_score}")

    # Show cache stats
    cache_stats = cache_manager.get_cache_stats()
    print(f"Cache stats: {cache_stats}")


def demo_batch_evaluation():
    """Demonstrate batch evaluation of multiple scenarios."""
    print("\n=== Demo with Batch Evaluation ===")

    calculator = CompositeRewardCalculator(judge=MockJudge(seed=456))

    # Multiple evaluation scenarios
    scenarios = [
        {
            "name": "Perfect Scenario",
            "input": EvaluationInput(
                user_query="Get user profile",
                expected_tools=["auth_tool", "profile_tool"],
                actual_tools=["auth_tool", "profile_tool"],
                agent_output="User profile retrieved successfully",
                token_cost=0.001,
                max_tools=3,
                max_cost=0.005
            )
        },
        {
            "name": "Inefficient Scenario",
            "input": EvaluationInput(
                user_query="Get user profile",
                expected_tools=["auth_tool", "profile_tool"],
                actual_tools=["auth_tool", "profile_tool", "cache_tool", "log_tool", "format_tool"],
                agent_output="User profile retrieved with extra processing",
                token_cost=0.008,
                max_tools=3,
                max_cost=0.005
            )
        },
        {
            "name": "Wrong Tools Scenario",
            "input": EvaluationInput(
                user_query="Get user profile",
                expected_tools=["auth_tool", "profile_tool"],
                actual_tools=["search_tool", "email_tool"],
                agent_output="Could not retrieve user profile",
                token_cost=0.003,
                max_tools=4,
                max_cost=0.006
            )
        }
    ]

    results = []
    for scenario in scenarios:
        result = calculator.calculate_reward(scenario["input"])
        results.append((scenario["name"], result))

    # Show comparison
    print("Scenario Comparison:")
    print("-" * 60)
    for name, result in results:
        print(f"{name:20} | Score: {result.final_score:5.2f} | "
              f"C:{result.component_scores.correctness:4.1f} "
              f"E:{result.component_scores.efficiency:4.1f} "
              f"$:{result.component_scores.cost:4.1f} "
              f"Q:{result.component_scores.quality:4.1f}")


def demo_llm_judge_setup():
    """Show how to set up real LLM judges (requires API keys)."""
    print("\n=== Demo: LLM Judge Setup (requires API keys) ===")

    print("To use real LLM judges, you would set up like this:")
    print()

    print("# OpenAI Judge")
    print("openai_judge = create_llm_judge('openai', 'your-api-key', 'gpt-4o-mini')")
    print("calculator = CompositeRewardCalculator(judge=openai_judge)")
    print()

    print("# Anthropic Judge")
    print("anthropic_judge = create_llm_judge('anthropic', 'your-api-key', 'claude-3-haiku-20240307')")
    print("calculator = CompositeRewardCalculator(judge=anthropic_judge)")
    print()

    print("# Google Gemini Judge")
    print("google_judge = create_llm_judge('google', 'your-api-key', 'gemini-1.5-flash')")
    print("calculator = CompositeRewardCalculator(judge=google_judge)")
    print()

    print("Note: Real judges will provide contextual evaluations based on:")
    print("- Tool selection appropriateness")
    print("- Missing essential tools")
    print("- Redundant or useless tool usage")
    print("- Output quality, formatting, and completeness")


if __name__ == "__main__":
    # Run all demonstrations
    demo_with_mock_judge()
    demo_with_tool_registry()
    demo_cache_functionality()
    demo_batch_evaluation()
    demo_llm_judge_setup()

    print("\n" + "="*60)
    print("Demo completed! Check the generated files:")
    print("- orchestrator_cache.db (cache database)")
    print("- demo_cache.db (demo cache)")
    print("="*60)