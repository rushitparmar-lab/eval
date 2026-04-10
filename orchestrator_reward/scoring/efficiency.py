"""Efficiency scoring function that penalizes excessive tool usage."""


def calculate_efficiency_score(tools_used: int, max_tools: int) -> float:
    """
    Calculate efficiency score based on tool usage.

    Penalizes the orchestrator for using unnecessary tools.
    Score decreases as tool usage approaches max_tools.

    Args:
        tools_used: Number of tools actually used by the agent
        max_tools: Maximum allowed tools for the task

    Returns:
        Float score between 0.0 and 10.0
        - 10.0: Used minimal tools (highly efficient)
        - 0.0: Used maximum allowed tools (inefficient)

    Examples:
        >>> calculate_efficiency_score(2, 5)
        6.0
        >>> calculate_efficiency_score(5, 5)
        0.0
        >>> calculate_efficiency_score(0, 5)
        10.0
    """
    if max_tools <= 0:
        raise ValueError("max_tools must be positive")
    if tools_used < 0:
        raise ValueError("tools_used cannot be negative")

    # Clamp tools_used to max_tools (no negative scores for exceeding limit)
    tools_used = min(tools_used, max_tools)

    # Calculate efficiency: 10 * (1.0 - tools_used/max_tools)
    efficiency_ratio = 1.0 - (tools_used / max_tools)
    score = 10.0 * efficiency_ratio

    # Ensure score is in valid range [0.0, 10.0]
    return max(0.0, min(10.0, score))