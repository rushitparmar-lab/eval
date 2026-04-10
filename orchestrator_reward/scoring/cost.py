"""Cost scoring function that penalizes high token consumption."""


def calculate_cost_score(actual_cost: float, max_cost: float) -> float:
    """
    Calculate cost score based on token consumption.

    Penalizes the orchestrator for excessive token usage.
    Score decreases as cost approaches max_cost.

    Args:
        actual_cost: Actual token cost incurred by the agent
        max_cost: Maximum allowed cost for the task

    Returns:
        Float score between 0.0 and 10.0
        - 10.0: Used minimal cost (highly cost-efficient)
        - 0.0: Used maximum allowed cost (cost-inefficient)

    Examples:
        >>> calculate_cost_score(0.002, 0.01)
        8.0
        >>> calculate_cost_score(0.01, 0.01)
        0.0
        >>> calculate_cost_score(0.0, 0.01)
        10.0
    """
    if max_cost <= 0:
        raise ValueError("max_cost must be positive")
    if actual_cost < 0:
        raise ValueError("actual_cost cannot be negative")

    # Clamp actual_cost to max_cost (no negative scores for exceeding limit)
    actual_cost = min(actual_cost, max_cost)

    # Calculate cost efficiency: 10 * (1.0 - actual_cost/max_cost)
    cost_ratio = 1.0 - (actual_cost / max_cost)
    score = 10.0 * cost_ratio

    # Ensure score is in valid range [0.0, 10.0]
    return max(0.0, min(10.0, score))