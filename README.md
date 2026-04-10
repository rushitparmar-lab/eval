# Orchestrator Reward Function System

A comprehensive Python system for evaluating orchestrator agent performance using composite scoring across four weighted dimensions:

- **Correctness (40%)**: Tool selection accuracy compared to expected tools
- **Efficiency (20%)**: Penalty for excessive tool usage
- **Cost (20%)**: Penalty for high token consumption
- **Quality (20%)**: Output formatting and completeness evaluation

## Features

✅ **Modular Architecture**: Clean separation of concerns with extensible components
✅ **Multi-Provider LLM Support**: OpenAI, Anthropic, Google Gemini integration
✅ **Smart Caching**: SQLite-based caching with hash-based exact matching
✅ **Mock Judges**: Deterministic testing with configurable mock evaluations
✅ **Tool Registry**: JSON-based tool metadata management
✅ **Comprehensive Testing**: Full test suite with edge case coverage
✅ **Batch Processing**: Evaluate multiple scenarios efficiently

## Installation

```bash
# Clone or copy the orchestrator_reward package to your project
# Install required dependencies
pip install openai anthropic google-generativeai
```

## Quick Start

### Basic Usage with Mock Judge

```python
from orchestrator_reward import CompositeRewardCalculator
from orchestrator_reward.reward_calculator import EvaluationInput
from orchestrator_reward.judges.mock_judge import MockJudge

# Initialize calculator
calculator = CompositeRewardCalculator(judge=MockJudge(seed=42))

# Create evaluation input
eval_input = EvaluationInput(
    user_query="Show Q3 sales data for electronics",
    expected_tools=["search_tool", "filter_tool", "summarize_tool"],
    actual_tools=["search_tool", "search_tool", "format_tool"],
    agent_output="Here's your Q3 electronics sales data: Total: $1.2M",
    token_cost=0.003,
    max_tools=5,
    max_cost=0.01
)

# Calculate reward
result = calculator.calculate_reward(eval_input)
print(f"Final Score: {result.final_score:.2f}/10")
```

### Real LLM Judge Integration

```python
from orchestrator_reward.judges.llm_judge import create_llm_judge

# OpenAI Judge
openai_judge = create_llm_judge('openai', 'your-api-key', 'gpt-4o-mini')
calculator = CompositeRewardCalculator(judge=openai_judge)

# Anthropic Judge
anthropic_judge = create_llm_judge('anthropic', 'your-api-key')
calculator = CompositeRewardCalculator(judge=anthropic_judge)

# Google Gemini Judge
google_judge = create_llm_judge('google', 'your-api-key')
calculator = CompositeRewardCalculator(judge=google_judge)
```

### Tool Registry Management

```python
from orchestrator_reward.tool_registry import ToolRegistry

# Load from JSON file
registry = ToolRegistry("tools.json")

# Or load from dictionary
tool_data = {
    "search_tool": {
        "name": "search_tool",
        "description": "Searches database",
        "category": "data"
    }
}
registry = ToolRegistry()
registry.load_from_dict(tool_data)

# Validate tools
validation = registry.validate_tools(["search_tool", "unknown_tool"])
print(validation)  # {'search_tool': True, 'unknown_tool': False}
```

## System Architecture

```
orchestrator_reward/
├── __init__.py                 # Main package exports
├── reward_calculator.py        # Composite reward calculator
├── cache_manager.py           # SQLite caching system
├── tool_registry.py           # JSON tool registry loader
├── judges/
│   ├── base_judge.py          # Abstract judge interface
│   ├── mock_judge.py          # Mock judge for testing
│   └── llm_judge.py           # Real LLM judge implementations
├── scoring/
│   ├── efficiency.py          # Tool count penalty function
│   └── cost.py               # Token cost penalty function
└── tests/
    ├── test_reward_calculator.py
    ├── test_cache_manager.py
    └── test_scoring_functions.py
```

## Scoring Details

### Efficiency Score
```python
score = 10 * (1.0 - tools_used/max_tools)
# Examples:
# 2/5 tools used = 6.0 points
# 5/5 tools used = 0.0 points
# 0/5 tools used = 10.0 points
```

### Cost Score
```python
score = 10 * (1.0 - actual_cost/max_cost)
# Examples:
# $0.002/$0.01 cost = 8.0 points
# $0.01/$0.01 cost = 0.0 points
# $0.00/$0.01 cost = 10.0 points
```

### LLM Judge Evaluation Criteria

**Correctness Judge:**
- Missing essential tools (inferred from context)
- Extra repetitive tools (same tool, same params)
- Extra useless tools (don't advance goal)
- Tool order (wrong order reduces score 1-2 points)

**Quality Judge:**
- Formatting and presentation
- Completeness of response
- Clarity and usefulness
- Response relevance to query

## Configuration

### Custom Weights
```python
custom_weights = {
    "correctness": 0.5,  # Emphasize correctness more
    "efficiency": 0.2,
    "cost": 0.1,
    "quality": 0.2
}

calculator = CompositeRewardCalculator(weights=custom_weights)
```

### Cache Configuration
```python
from orchestrator_reward.cache_manager import CacheManager

# Custom cache database
cache = CacheManager("my_cache.db")
calculator = CompositeRewardCalculator(cache_manager=cache)

# Cache statistics
stats = cache.get_cache_stats()
print(f"Cached entries: {stats['total_entries']}")
```

## Running Tests

```bash
# Run all tests
python run_tests.py

# Run specific test file
python -m unittest orchestrator_reward.tests.test_reward_calculator

# Run with verbose output
python -m unittest orchestrator_reward.tests.test_reward_calculator -v
```

## Examples

See `example_usage.py` for comprehensive demonstrations of:
- Mock judge usage
- Tool registry functionality
- Cache behavior
- Batch evaluation
- LLM judge setup

```bash
python example_usage.py
```

## API Reference

### EvaluationInput
```python
@dataclass
class EvaluationInput:
    user_query: str           # Original user query
    expected_tools: List[str] # Reference tools (from dataset)
    actual_tools: List[str]   # Tools actually selected
    agent_output: str         # Final agent response
    token_cost: float         # Actual token cost
    max_tools: int           # Maximum allowed tools
    max_cost: float          # Maximum allowed cost
```

### RewardResult
```python
@dataclass
class RewardResult:
    final_score: float           # Composite score 0-10
    component_scores: ComponentScores  # Individual scores
    weights: Dict[str, float]    # Applied weights

    def to_dict(self) -> dict   # JSON serialization
```

## Performance Considerations

- **Caching**: LLM judge results are cached automatically using SHA-256 hashes
- **Batch Processing**: Process multiple evaluations efficiently with shared cache
- **Provider Selection**: Choose appropriate LLM model based on speed/accuracy tradeoffs:
  - Fast: `gpt-4o-mini`, `claude-3-haiku`, `gemini-1.5-flash`
  - Accurate: `gpt-4`, `claude-3-sonnet`, `gemini-1.5-pro`

## Future Enhancements

The architecture supports easy extension for:
- **Semantic Cache Similarity**: Using embeddings for ~90% similar query matching
- **Additional Scoring Components**: Custom scoring dimensions beyond the core 4
- **Tool Importance Weighting**: Marking critical tools in registry metadata
- **Prompt Engineering**: Customizable judge prompts per use case

## Requirements

- Python 3.10+
- `sqlite3` (built-in)
- `hashlib` (built-in)
- `json` (built-in)
- Optional: `openai`, `anthropic`, `google-generativeai` for real LLM judges

## License

This project is provided as-is for evaluation and integration purposes.